"""PD and EPD-specific vLLM deployment sequencing."""

import logging
from typing import Any

import ray

from vime.backends.vllm_utils.engine_group import ServerGroup, ServerGroupPlacement
from vime.backends.vllm_utils.vllm_config import ModelConfig

logger = logging.getLogger(__name__)


def start_pd_server_groups(
    model_config: ModelConfig,
    placement: ServerGroupPlacement,
    router_ip: str | None,
    router_port: int | None,
    port_cursors: dict[str, int],
    *,
    register_to_router: bool = True,
) -> tuple[list[ServerGroup], list[Any], dict[str, int]]:
    """Start prefill/decode groups without waiting for final engine initialization."""
    server_groups = []
    init_handles = []
    for group_config in model_config.server_groups:
        group = placement.create(group_config, router_ip, router_port)
        group.register_to_router = register_to_router
        handles, port_cursors = group.start_engines(port_cursors)
        init_handles.extend(handles)
        server_groups.append(group)
    return server_groups, init_handles, port_cursors


def start_epd_server_groups(
    model_config: ModelConfig,
    placement: ServerGroupPlacement,
    router_ip: str | None,
    router_port: int | None,
    port_cursors: dict[str, int],
    *,
    register_to_router: bool = True,
) -> tuple[list[ServerGroup], list[Any], dict[str, int], list[str]]:
    """Start encoder groups first, then return their endpoints for rollout."""
    server_groups = []
    transfer_overrides = {
        "ec_transfer_config": {
            "ec_connector": "ECCPUConnector",
            "ec_connector_extra_config": {
                "ec_cpu_bytes": 1_000_000_000,
                "ec_enable_nixl": True,
            },
        },
    }

    encoder_urls: list[str] = []
    for group_config in model_config.server_groups:
        if group_config.worker_type != "encoder":
            continue
        group = placement.create(
            group_config,
            router_ip,
            router_port,
            overrides_extra=transfer_overrides,
        )
        group.register_to_router = register_to_router
        handles, port_cursors = group.start_engines(port_cursors)
        if handles:
            ray.get(handles)
        urls = ray.get([engine.get_url.remote() for engine in group.engines])
        encoder_urls.extend(url for url in urls if url is not None)
        server_groups.append(group)

    logger.info(f"EPD phase 1 done: collected {len(encoder_urls)} encoder URLs: {encoder_urls}")

    init_handles = []
    for group_config in model_config.server_groups:
        if group_config.worker_type == "encoder":
            continue
        overrides_extra = (
            transfer_overrides if encoder_urls and group_config.worker_type in ("prefill", "regular") else None
        )
        group = placement.create(
            group_config,
            router_ip,
            router_port,
            overrides_extra=overrides_extra,
        )
        group.register_to_router = register_to_router
        handles, port_cursors = group.start_engines(port_cursors)
        init_handles.extend(handles)
        server_groups.append(group)

    return server_groups, init_handles, port_cursors, encoder_urls


def collect_pd_urls(server_groups: list[ServerGroup]) -> tuple[list[tuple[str, None]], list[str]]:
    """Use allocated node-0 addresses without waiting on engine actor RPCs."""
    prefill_urls = []
    decode_urls = []
    for group in server_groups:
        for index, url in group.engine_urls.items():
            if index % group.nodes_per_engine or group.all_engines[index] is None:
                continue
            if group.worker_type == "prefill":
                prefill_urls.append((url, None))
            elif group.worker_type == "decode":
                decode_urls.append(url)
    return prefill_urls, decode_urls
