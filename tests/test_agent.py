"""
tests/test_agent.py

Tests for the agent loop (src/genie/agent.py).

Covers:
- Text-only response: loop exits after one LLM call (no tool_calls)
- Tool call response: tool is executed, ToolMessage appended, loop continues
- Multi-turn: tool result feeds back into LLM for a follow-up response
- Unknown tool name: error string returned as ToolMessage (no crash)
- Tool execution error: exception caught, error string returned as ToolMessage
- Maximum iterations: loop breaks at 25 to prevent infinite loops
- Message list structure: SystemMessage first, correct alternating order
- Truncation: tool results longer than 2000 chars are truncated
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_ai_message(content="", tool_calls=None):
    """Build an AIMessage, optionally with tool_calls."""
    return AIMessage(content=content, tool_calls=tool_calls or [])


def make_tool_call(name, args, call_id="call_1"):
    """Build a tool call dict as returned by the LLM."""
    return {"name": name, "args": args, "id": call_id}


def make_mock_tool(name, return_value="tool result"):
    """Build a mock LangChain tool that returns a fixed string."""
    tool = MagicMock()
    tool.name = name
    tool.ainvoke = AsyncMock(return_value=return_value)
    return tool


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm():
    """A mock LLM with bind_tools that returns itself."""
    llm = MagicMock()
    llm.bind_tools.return_value = llm
    return llm


@pytest.fixture
def simple_tool():
    """A mock tool named 'echo_tool'."""
    return make_mock_tool("echo_tool", return_value="echo result")


@pytest.fixture
def agent(mock_llm, simple_tool):
    """An Agent instance with a mock LLM and one mock tool."""
    from genie.agent import Agent

    return Agent(mock_llm, [simple_tool], system_prompt="You are Genie.")


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestAgentInit:
    """Tests for Agent.__init__."""

    def test_messages_start_with_system_message(self, agent):
        """Agent initializes messages list with SystemMessage as first entry."""
        assert len(agent.messages) == 1
        assert isinstance(agent.messages[0], SystemMessage)
        assert "Genie" in agent.messages[0].content

    def test_tools_dict_keyed_by_name(self, mock_llm, simple_tool):
        """Agent builds a name→tool lookup dict from the tools list."""
        from genie.agent import Agent

        a = Agent(mock_llm, [simple_tool], system_prompt="test")
        assert "echo_tool" in a.tools
        assert a.tools["echo_tool"] is simple_tool

    def test_llm_has_tools_bound(self, mock_llm, simple_tool):
        """Agent calls llm.bind_tools() during initialization."""
        from genie.agent import Agent

        Agent(mock_llm, [simple_tool], system_prompt="test")
        mock_llm.bind_tools.assert_called_once_with([simple_tool])


# ---------------------------------------------------------------------------
# Text-only response (no tool calls)
# ---------------------------------------------------------------------------


class TestTextOnlyResponse:
    """Agent loop exits immediately when LLM returns no tool_calls."""

    @pytest.mark.asyncio
    async def test_exits_after_one_llm_call(self, agent):
        """If LLM returns a text response with no tool_calls, run() returns after one iteration."""
        text_response = make_ai_message(content="Hello! Here is your answer.")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, return_value=text_response):
            await agent.run("What is LangChain?")

        # Messages: SystemMessage + HumanMessage + AIMessage = 3
        assert len(agent.messages) == 3
        assert isinstance(agent.messages[1], HumanMessage)
        assert isinstance(agent.messages[2], AIMessage)

    @pytest.mark.asyncio
    async def test_human_message_content_is_user_input(self, agent):
        """The HumanMessage appended to messages contains exactly the user input."""
        text_response = make_ai_message(content="Sure!")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, return_value=text_response):
            await agent.run("tell me about LCEL")

        assert agent.messages[1].content == "tell me about LCEL"


# ---------------------------------------------------------------------------
# Tool call response
# ---------------------------------------------------------------------------


class TestToolCallResponse:
    """Agent loop executes tools and loops back when LLM returns tool_calls."""

    @pytest.mark.asyncio
    async def test_tool_is_invoked(self, agent, simple_tool):
        """When LLM returns a tool_call, the corresponding tool's ainvoke is called."""
        tool_response = make_ai_message(
            content="I'll use echo_tool.",
            tool_calls=[make_tool_call("echo_tool", {"input": "hello"})],
        )
        final_response = make_ai_message(content="Done!")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, side_effect=[tool_response, final_response]):
            await agent.run("run echo_tool")

        simple_tool.ainvoke.assert_called_once_with({"input": "hello"})

    @pytest.mark.asyncio
    async def test_tool_message_appended_with_correct_id(self, agent, simple_tool):
        """A ToolMessage with the correct tool_call_id is appended after execution."""
        tool_response = make_ai_message(
            tool_calls=[make_tool_call("echo_tool", {}, call_id="call_abc")]
        )
        final_response = make_ai_message(content="Done!")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, side_effect=[tool_response, final_response]):
            await agent.run("use echo_tool")

        tool_messages = [m for m in agent.messages if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert tool_messages[0].tool_call_id == "call_abc"
        assert tool_messages[0].content == "echo result"

    @pytest.mark.asyncio
    async def test_llm_called_twice_for_one_tool_call(self, agent, simple_tool):
        """LLM is called again after tool execution to generate the final response."""
        tool_response = make_ai_message(tool_calls=[make_tool_call("echo_tool", {})])
        final_response = make_ai_message(content="All done.")

        stream_mock = AsyncMock(side_effect=[tool_response, final_response])

        with patch("genie.agent.stream_response", stream_mock):
            await agent.run("test")

        assert stream_mock.call_count == 2

    @pytest.mark.asyncio
    async def test_message_order_with_tool_call(self, agent, simple_tool):
        """Message list follows the required order: System, Human, AI, Tool, AI."""
        tool_response = make_ai_message(
            content="Using tool.",
            tool_calls=[make_tool_call("echo_tool", {})],
        )
        final_response = make_ai_message(content="Done.")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, side_effect=[tool_response, final_response]):
            await agent.run("test ordering")

        types = [type(m).__name__ for m in agent.messages]
        assert types == ["SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]


# ---------------------------------------------------------------------------
# Multiple tool calls in one response
# ---------------------------------------------------------------------------


class TestMultipleToolCalls:
    """LLM can request multiple tools in a single response."""

    @pytest.mark.asyncio
    async def test_all_tools_invoked_in_order(self, mock_llm):
        """All tool_calls in a single AIMessage are executed before the next LLM call."""
        tool_a = make_mock_tool("tool_a", return_value="result_a")
        tool_b = make_mock_tool("tool_b", return_value="result_b")

        from genie.agent import Agent

        agent = Agent(mock_llm, [tool_a, tool_b], system_prompt="test")

        multi_tool_response = make_ai_message(
            tool_calls=[
                make_tool_call("tool_a", {}, call_id="call_1"),
                make_tool_call("tool_b", {}, call_id="call_2"),
            ]
        )
        final_response = make_ai_message(content="Both done.")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, side_effect=[multi_tool_response, final_response]):
            await agent.run("use both tools")

        tool_a.ainvoke.assert_called_once()
        tool_b.ainvoke.assert_called_once()

        tool_messages = [m for m in agent.messages if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 2
        assert {tm.content for tm in tool_messages} == {"result_a", "result_b"}


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Agent handles tool errors gracefully without crashing."""

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_message(self, agent):
        """Calling an unknown tool name returns an error string as ToolMessage."""
        tool_response = make_ai_message(
            tool_calls=[make_tool_call("nonexistent_tool", {}, call_id="call_x")]
        )
        final_response = make_ai_message(content="Sorry about that.")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, side_effect=[tool_response, final_response]):
            await agent.run("use fake tool")

        tool_messages = [m for m in agent.messages if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert "nonexistent_tool" in tool_messages[0].content
        assert "Error" in tool_messages[0].content or "Unknown" in tool_messages[0].content

    @pytest.mark.asyncio
    async def test_tool_exception_returns_error_message(self, mock_llm):
        """If a tool raises an exception, the error is captured as a ToolMessage."""
        bad_tool = MagicMock()
        bad_tool.name = "bad_tool"
        bad_tool.ainvoke = AsyncMock(side_effect=RuntimeError("disk full"))

        from genie.agent import Agent

        agent = Agent(mock_llm, [bad_tool], system_prompt="test")

        tool_response = make_ai_message(tool_calls=[make_tool_call("bad_tool", {})])
        final_response = make_ai_message(content="I see an error occurred.")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, side_effect=[tool_response, final_response]):
            await agent.run("break something")

        tool_messages = [m for m in agent.messages if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert "disk full" in tool_messages[0].content or "RuntimeError" in tool_messages[0].content


# ---------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------


class TestTruncation:
    """Tool results longer than ~2000 chars are truncated."""

    @pytest.mark.asyncio
    async def test_long_tool_result_is_truncated(self, mock_llm):
        """A tool result exceeding 2000 chars is truncated in the ToolMessage."""
        long_result = "x" * 5000
        long_tool = make_mock_tool("big_reader", return_value=long_result)

        from genie.agent import Agent

        agent = Agent(mock_llm, [long_tool], system_prompt="test")

        tool_response = make_ai_message(tool_calls=[make_tool_call("big_reader", {})])
        final_response = make_ai_message(content="Done.")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, side_effect=[tool_response, final_response]):
            await agent.run("read a big file")

        tool_messages = [m for m in agent.messages if isinstance(m, ToolMessage)]
        assert len(tool_messages[0].content) < 5000
        assert "truncated" in tool_messages[0].content

    @pytest.mark.asyncio
    async def test_short_tool_result_not_truncated(self, agent, simple_tool):
        """A short tool result is passed through unchanged."""
        tool_response = make_ai_message(tool_calls=[make_tool_call("echo_tool", {})])
        final_response = make_ai_message(content="Done.")

        with patch("genie.agent.stream_response", new_callable=AsyncMock, side_effect=[tool_response, final_response]):
            await agent.run("short result")

        tool_messages = [m for m in agent.messages if isinstance(m, ToolMessage)]
        assert tool_messages[0].content == "echo result"


# ---------------------------------------------------------------------------
# Maximum iterations
# ---------------------------------------------------------------------------


class TestMaxIterations:
    """Agent loop enforces a maximum iteration count to prevent infinite loops."""

    @pytest.mark.asyncio
    async def test_loop_breaks_at_max_iterations(self, mock_llm):
        """Agent exits the loop after 25 iterations even if LLM keeps calling tools."""
        from genie.agent import Agent

        always_calls_tool = make_mock_tool("infinite_tool", return_value="keep going")
        agent = Agent(mock_llm, [always_calls_tool], system_prompt="test")

        # LLM always responds with a tool call (never terminates on its own)
        looping_response = make_ai_message(
            tool_calls=[make_tool_call("infinite_tool", {})],
        )

        with patch("genie.agent.stream_response", new_callable=AsyncMock, return_value=looping_response):
            # Should not raise or loop forever
            await agent.run("loop forever")

        # Confirm the tool was called many times but the loop stopped
        assert always_calls_tool.ainvoke.call_count <= 25
