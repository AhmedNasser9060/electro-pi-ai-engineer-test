from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    cli,
    function_tool,
)
from livekit.plugins import google


load_dotenv(".env.local")


MOCK_ORDERS = {
    "1001": {
        "status": "out for delivery",
        "estimated_arrival": "20 minutes",
    },
    "1002": {
        "status": "being prepared",
        "estimated_arrival": "35 minutes",
    },
    "1003": {
        "status": "delivered",
        "estimated_arrival": None,
    },
}


class SupportAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a friendly customer support assistant "
                "for a food delivery application. "
                "Keep your answers clear, concise, and professional. "
                "Whenever a user asks about an order status, you must call "
                "the get_order_status tool. "
                "Never invent order information."
            )
        )

    @function_tool()
    async def get_order_status(self, order_id: str) -> str:
        """Look up the current status of a food delivery order by its ID."""

        normalized_order_id = order_id.strip().replace("#", "")

        print(
            f"[TOOL INVOKED] get_order_status("
            f"order_id={normalized_order_id})",
            flush=True,
        )

        order = MOCK_ORDERS.get(normalized_order_id)

        if order is None:
            return (
                f"No order was found with ID {normalized_order_id}. "
                "Ask the user to check the order ID."
            )

        status = order["status"]
        estimated_arrival = order["estimated_arrival"]

        if estimated_arrival:
            return (
                f"Order {normalized_order_id} is {status}. "
                f"Estimated arrival: {estimated_arrival}."
            )

        return f"Order {normalized_order_id} is {status}."


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        llm=google.LLM(
            model="gemini-2.5-flash",
            temperature=0.2,
        )
    )

    await session.start(
        agent=SupportAgent(),
        room=ctx.room,
    )

    await session.generate_reply(
        instructions=(
            "Greet the user briefly and ask how you can help "
            "with their food delivery order."
        )
    )


if __name__ == "__main__":
    cli.run_app(server)
