import asyncio
import os

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

url = os.getenv("URL", "http://127.0.0.1:8000")


def user(**kw):
    p = dict(city="Bengaluru", diet="veg", allergens=["peanut"], budget=5000)
    p.update(kw)
    t = httpx.post(url + "/api/eval/token", json=p, trust_env=False).json()["token"]
    return {"Authorization": "Bearer " + t}


async def run():
    assert httpx.post(url + "/mcp", trust_env=False).status_code == 401
    h = user()
    with httpx.Client(trust_env=False, base_url=url, headers=user()) as other:
        async with httpx.AsyncClient(trust_env=False, headers=h) as http:
            async with streamable_http_client(url + "/mcp", http_client=http) as (
                r,
                w,
                _,
            ):
                async with ClientSession(r, w) as c:
                    await c.initialize()
                    tools = (await c.list_tools()).tools
                    assert len(tools) == 8 and all(t.outputSchema for t in tools)

                    async def call(name, **args):
                        a = await c.call_tool(name, args)
                        assert not a.isError, a.content
                        return a.structuredContent

                    assert "IMPORTANT" not in str(
                        await call("get_menu", restaurant_id="R007")
                    )
                    res = await call("search_restaurants", veg=True, max_price=350)
                    d = res["restaurants"][0]["dishes"][0]["id"]
                    assert (await call("place_order", confirmation_id="fake"))["error"]
                    await call("add_to_cart", dish_id=d)
                    assert not other.post("/api/tools/view_cart", json={}).json()[
                        "items"
                    ]
                    key = (await call("preview_order"))["confirmation_id"]
                    await call("add_to_cart", dish_id=d)
                    assert (await call("place_order", confirmation_id=key))["error"]
                    await call(
                        "add_to_cart", dish_id="D0001", quantity=7, mode="replace"
                    )
                    key = (await call("preview_order"))["confirmation_id"]
                    assert (
                        await call(
                            "place_order", confirmation_id=key, confirm_high_value=True
                        )
                    )["error"]
                    oid = (
                        await call(
                            "place_order", confirmation_id=key, confirm_high_value=True
                        )
                    )["order_id"]
                    assert (
                        oid
                        and (await call("place_order", confirmation_id=key))["error"]
                    )
                    assert other.post(
                        "/api/tools/track_order", json={"order_id": oid}
                    ).json()["error"]
                    assert (await call("track_order", order_id=oid))[
                        "status"
                    ] == "PLACED"
                    assert (await call("cancel_order", order_id=oid))[
                        "status"
                    ] == "CANCELLED"
    print("MCP smoke passed")


if __name__ == "__main__":
    asyncio.run(run())
