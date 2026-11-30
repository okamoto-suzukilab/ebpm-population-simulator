import ast
import asyncio
import importlib
import inspect
import pkgutil
import textwrap
from collections.abc import Iterable

from fastapi import APIRouter
from fastapi.routing import APIRoute

import app.api.routes as routes_package


def import_route_routers() -> list[APIRouter]:
    # app.routes を走査しないのは、FastAPI 0.142 以降の include_router が
    # 子ルーターを非公開の _IncludedRouter として入れ子で保持し、APIRoute が
    # app.routes に現れないため。各モジュールの公開属性 router を直接読む。
    modules = (
        importlib.import_module(f"{routes_package.__name__}.{module_info.name}")
        for module_info in pkgutil.iter_modules(routes_package.__path__)
    )
    return [module.router for module in modules]


def contains_await(function) -> bool:
    function_node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    return any(
        isinstance(node, (ast.Await, ast.AsyncFor, ast.AsyncWith))
        for node in ast.walk(function_node)
    )


def list_async_handlers_without_await(routers: Iterable[APIRouter]) -> list[str]:
    return [
        f"{route.endpoint.__module__}.{route.endpoint.__name__}"
        for router in routers
        for route in router.routes
        if isinstance(route, APIRoute)
        and inspect.iscoroutinefunction(route.endpoint)
        and not contains_await(route.endpoint)
    ]


def test_route_handlers_without_await_are_sync_functions():
    assert list_async_handlers_without_await(import_route_routers()) == []


def test_async_handler_without_await_is_reported():
    router = APIRouter()

    @router.post("/explain")
    async def explain_with_blocking_llm_call():
        return {"explanation": "本文"}

    assert list_async_handlers_without_await([router]) == [
        f"{__name__}.explain_with_blocking_llm_call"
    ]


def test_async_handler_with_await_and_sync_handler_are_not_reported():
    router = APIRouter()

    @router.post("/upload")
    async def read_upload_asynchronously():
        await asyncio.sleep(0)

    @router.get("/options")
    def list_options():
        return []

    assert list_async_handlers_without_await([router]) == []
