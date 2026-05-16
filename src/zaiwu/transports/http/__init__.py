"""API gateway for Zaiwu platform resources."""

from zaiwu.transports.http.gateway import GatewayApplication, create_gateway_application

__all__ = ["GatewayApplication", "create_gateway_application"]
