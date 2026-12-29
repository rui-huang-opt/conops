import struct
from collections.abc import KeysView, Mapping
from urllib.parse import urlsplit

import numpy as np
from numpy.typing import NDArray

from ._core import CoreNetwork
from .transform import Identity, Transform

_META_LENGTH = struct.Struct("!I")


def _parse_tcp_endpoint(endpoint: str) -> tuple[str, int]:
    try:
        parsed = urlsplit(endpoint)
        host, port = parsed.hostname, parsed.port

        if (
            parsed.scheme != "tcp"
            or not host
            or ":" in host  # No IPv6
            or not port
            or parsed.username is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid TCP endpoint: {endpoint!r}") from exc

    return f"{host}:{port}", port


def _prepare(state: NDArray, transform: Transform) -> tuple[bytes, NDArray[np.uint8]]:
    meta, payload = transform.encode(state)
    contiguous = np.ascontiguousarray(payload)
    return meta, contiguous.reshape(-1).view(np.uint8)


def _unpack(view: memoryview, transform: Transform) -> NDArray:
    if len(view) < _META_LENGTH.size:
        raise ValueError("Invalid state frame: missing metadata length")

    (meta_length,) = _META_LENGTH.unpack_from(view)
    offset = _META_LENGTH.size + meta_length

    if offset > len(view):
        raise ValueError("Invalid state frame: truncated metadata")

    meta = bytes(view[_META_LENGTH.size : offset])
    payload = view[offset:]

    return transform.decode(meta, payload)


class Network:
    """Synchronous neighbor exchanges of NumPy arrays over the Rust backend.

    Parameters
    ----------
    node_id : str
        Unique identifier for this node within the group.

    neighbors : Mapping[str, float]
        Initial neighbor IDs and their associated weights.

    group_id : str, optional
        Group identifier for UDP discovery. Defaults to ``"default"``.

    port : int, optional
        Local TCP listening port. Defaults to ``0`` for automatic assignment.
        With ``peer_endpoints``, the local port is taken from this node's endpoint.

    transform : Transform | None, optional
        Default transform for exchanged states. Defaults to ``Identity()``.
        Pass a transform to an exchange method to override it for that
        call only. Passing ``None`` uses the network default.

    peer_endpoints : Mapping[str, str] | None, optional
        TCP endpoints for this node and every neighbor, e.g.
        ``{"0": "tcp://node-0:5000", "1": "tcp://node-1:5000"}``.
        When provided, disables UDP discovery and uses the configured
        addresses for initial connection attempts.
        When ``None``, neighbors are discovered through UDP scouting.

    interface : str | None, optional
        Network interface used for UDP discovery and TCP communication,
        e.g. ``"wlan1"``. The interface must have exactly one IPv4 address.
        Interface selection uses IPv4 binding rather than direct device
        binding. When ``None``, the operating system selects the interface.

    max_message_size : int, optional
        Maximum encoded DATA frame size in bytes, excluding the TCP length
        prefix. Defaults to 64 MiB.

    max_early_bytes : int, optional
        Maximum future-exchange DATA buffered in total in bytes.
        Defaults to 128 MiB.

    epoch : int, optional
        Initial topology version. Defaults to 0. All neighboring nodes must
        use the same epoch; a new node may start directly in a later epoch.

    Notes
    -----
    ``max_early_bytes`` must be at least ``max_message_size``.

    Exchange IDs are generated internally by Rust. Neighboring nodes must
    perform exchanges in the same logical order and use compatible
    transforms for each exchange. Transforms are not negotiated.

    Connection attempts are retried while configuring a topology. The peer
    set remains fixed during each epoch. A coordinated call to
    ``reconfigure()`` can install a new topology between exchanges.

    The network follows a fail-fast design. Established connection failures
    and failed submitted exchanges invalidate the current session. No
    transparent reconnection or message replay is performed. Recovery
    must be coordinated by the application.
    """

    def __init__(
        self,
        node_id: str,
        neighbors: Mapping[str, float],
        *,
        group_id: str = "default",
        port: int = 0,
        transform: Transform | None = None,
        peer_endpoints: Mapping[str, str] | None = None,
        interface: str | None = None,
        max_message_size: int = 64 * 1024 * 1024,
        max_early_bytes: int = 128 * 1024 * 1024,
        epoch: int = 0,
    ) -> None:
        self._node_id = node_id
        self._neighbors = dict(neighbors)
        self._transform = transform if transform is not None else Identity()

        addresses = None
        if peer_endpoints is not None:
            port, addresses = self._resolve_peer_endpoints(
                peer_endpoints,
                port,
                self._neighbors,
            )

        self._port = port
        self._static_endpoints = peer_endpoints is not None

        self._core = CoreNetwork(
            node_id,
            port,
            neighbors=list(self._neighbors),
            group_id=group_id,
            addresses=addresses,
            interface=interface,
            max_message_size=max_message_size,
            max_early_bytes=max_early_bytes,
            epoch=epoch,
        )

    @property
    def node_id(self) -> str:
        return self._node_id

    @property
    def neighbors(self) -> KeysView[str]:
        return self._neighbors.keys()

    @property
    def degree(self) -> int:
        return len(self._neighbors)

    @property
    def epoch(self) -> int:
        """The current topology version."""
        return self._core.epoch

    def start(self) -> None:
        self._core.start()

    def wait_connected(self, timeout: float | None = None) -> None:
        """Wait for the configured, fixed set of neighbors to connect."""
        self._core.wait_connected(timeout=timeout)

    def connect(self, peer_id: str, address: str) -> None:
        """Manually connect to a neighbor before the first exchange."""
        self._core.connect(peer_id, address)

    def peers(self) -> list[str]:
        """Return currently connected peer IDs."""
        return self._core.peers()

    def reconfigure(
        self,
        neighbors: Mapping[str, float],
        *,
        epoch: int,
        peer_endpoints: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> None:
        """
        Replace the current topology and wait for all configured neighbors.

        Connections to retained neighbors are reused, removed connections are
        closed, and new connections are established. Exchange IDs reset to zero.

        Parameters
        ----------
        neighbors : Mapping[str, float]
            New neighbor IDs and their associated weights.

        epoch : int
            Target topology epoch. Must be explicitly specified and greater
            than the current epoch.

        peer_endpoints : Mapping[str, str] | None, optional
            Updated TCP endpoints for the local node and all new neighbors.
            Required in static mode and omitted in automatic discovery mode.
            The local port and retained peer endpoints must remain unchanged.

        timeout : float | None, optional
            Timeout in seconds for the entire reconfiguration process.
            Must be positive if specified. Defaults to None (no timeout).

        Notes
        -----
        Participants must coordinate reconfiguration at an exchange boundary
        using the same target epoch. Departing nodes may close gracefully,
        and joining nodes may start with the new epoch.

        The local listening port and discovery mode remain unchanged.

        Do not overlap reconfiguration with other network operations.
        If reconfiguration fails after submission, close the network before
        attempting coordinated recovery.
        """
        if (peer_endpoints is not None) != self._static_endpoints:
            raise ValueError(
                "reconfigure must preserve discovery mode; "
                "static mode requires peer_endpoints"
            )

        new_neighbors = dict(neighbors)
        addresses = None
        if peer_endpoints is not None:
            _, addresses = self._resolve_peer_endpoints(
                peer_endpoints,
                self._port,
                new_neighbors,
            )

        self._core.reconfigure(
            list(new_neighbors),
            epoch=epoch,
            addresses=addresses,
            timeout=timeout,
        )

        self._neighbors = new_neighbors

    def close(self, timeout: float = 5.0) -> None:
        """
        Close the network and release its resources.

        By default, perform a graceful FINISH handshake with all neighbors.
        Normal shutdown requires neighboring nodes to complete the same
        number of exchanges.

        Inactive, failed, or incompletely initialized sessions are closed
        without a FINISH handshake.

        Set ``timeout=0`` to stop immediately.

        Resources are released even if graceful shutdown fails or times out.
        """
        try:
            if timeout != 0:
                self._core.drain(timeout=timeout)
        finally:
            self._core.close()

    def _resolve_peer_endpoints(
        self,
        peer_endpoints: Mapping[str, str],
        port: int,
        neighbors: Mapping[str, float],
    ) -> tuple[int, dict[str, str]]:
        expected = set(neighbors) | {self._node_id}
        provided = set(peer_endpoints)

        if provided != expected:
            missing = expected - provided
            extra = provided - expected
            raise ValueError(
                "peer_endpoints must cover this node and all neighbors; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )

        parsed = {
            peer_id: _parse_tcp_endpoint(peer_endpoints[peer_id])
            for peer_id in expected
        }

        local_port = parsed[self._node_id][1]
        if port not in (0, local_port):
            raise ValueError(f"Port mismatch: {port} != {local_port}")

        addresses = {peer_id: parsed[peer_id][0] for peer_id in neighbors}

        return local_port, addresses

    def exchange(
        self,
        state: NDArray,
        *,
        transform: Transform | None = None,
        timeout: float | None = None,
        copy: bool = True,
    ) -> dict[str, NDArray]:
        """
        Exchange ``state`` with all fixed neighbors.

        ``transform`` overrides the network default for encoding and decoding
        this exchange only. Pass ``Identity()`` to bypass a default transform.

        ``copy=False`` borrows the prepared NumPy payload instead of creating
        an independent Rust send snapshot. The submitted storage must not be
        modified (including through aliases or reused Transform buffers)
        while background writers may still access it.

        Exchange return or timeout does not signal that this storage is
        free to overwrite.

        A failed submitted exchange invalidates the current session.
        """
        transform = self._transform if transform is None else transform
        meta, payload = _prepare(state, transform)
        incoming = self._core.exchange_array(meta, payload, timeout=timeout, copy=copy)
        return {nbr: _unpack(frame, transform) for nbr, frame in incoming.items()}

    def exchange_with_local(
        self,
        state: NDArray,
        *,
        transform: Transform | None = None,
        timeout: float | None = None,
        copy: bool = True,
    ) -> tuple[NDArray, dict[str, NDArray]]:
        """
        Exchange a state with all neighbors and return its local reconstruction.

        The local state is decoded from the same encoded payload sent to
        neighbors, ensuring consistent reconstruction even when the transform
        uses randomized encoding.

        Parameters
        ----------
        state : NDArray
            The local state to exchange.
        transform : Transform | None, optional
            Transform for encoding, local reconstruction and neighbor decoding.
            ``None`` uses the network default.
        timeout : float | None, optional
            Maximum waiting time in seconds. None allows indefinite waiting.
        copy : bool, optional
            Whether to copy the outgoing payload into an independent snapshot.
            The same borrowing restrictions as ``exchange()`` apply.

        Returns
        -------
        local : NDArray
            The locally decoded state.
        received : dict[str, NDArray]
            The decoded states received from each neighbor.
        """
        transform = self._transform if transform is None else transform
        meta, payload = _prepare(state, transform)

        incoming = self._core.exchange_array(meta, payload, timeout=timeout, copy=copy)

        local = transform.decode(meta, payload.data)
        received = {nbr: _unpack(frame, transform) for nbr, frame in incoming.items()}

        return local, received

    def neighborwise_exchange(
        self,
        state_map: Mapping[str, NDArray],
        *,
        transform: Transform | None = None,
        timeout: float | None = None,
        copy: bool = True,
    ) -> dict[str, NDArray]:
        """
        Exchange a different state with each neighbor.

        ``transform`` overrides the network default for this exchange. All
        neighbors share one instance. Its state is not isolated per peer.

        With ``copy=False``, the Rust sender borrows each prepared NumPy
        payload instead of copying it into an owned frame. The submitted
        memory (including aliases or shared Transform buffers) must remain
        unchanged while background writers may still access it.

        Returning or timing out does not certify buffer release. Use newly
        allocated arrays for subsequent updates, or retain ``copy=True``
        when the original storage may be overwritten.

        A failed submitted exchange invalidates the current session.
        """
        expected = set(self._neighbors)
        provided = set(state_map)
        if provided != expected:
            missing = expected - provided
            extra = provided - expected
            raise ValueError(
                "state_map must cover exactly the configured neighbors; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )

        transform = self._transform if transform is None else transform
        prepared = {nbr: _prepare(state_map[nbr], transform) for nbr in self._neighbors}
        incoming = self._core.neighborwise_exchange_array(
            states=prepared,
            timeout=timeout,
            copy=copy,
        )
        return {nbr: _unpack(frame, transform) for nbr, frame in incoming.items()}

    def laplacian(
        self,
        state: NDArray,
        *,
        transform: Transform | None = None,
        timeout: float | None = None,
        copy: bool = True,
    ) -> NDArray:
        """
        Compute degree * state - sum(neighbor states).

        ``transform`` overrides the network default for this exchange.
        The local term uses the original ``state``.
        """
        received = self.exchange(state, transform=transform, timeout=timeout, copy=copy)
        result = len(self._neighbors) * state
        for nbr in self._neighbors:
            result -= received[nbr]
        return result

    def weighted_mix(
        self,
        state: NDArray,
        *,
        transform: Transform | None = None,
        timeout: float | None = None,
        copy: bool = True,
    ) -> NDArray:
        """
        Compute (1 - sum(weights)) * state + sum(weight * neighbor state).

        ``transform`` overrides the network default for this exchange.
        The local term uses the original ``state``.
        """
        received = self.exchange(state, transform=transform, timeout=timeout, copy=copy)
        result = (1.0 - sum(self._neighbors.values())) * state
        for nbr, weight in self._neighbors.items():
            result += weight * received[nbr]
        return result
