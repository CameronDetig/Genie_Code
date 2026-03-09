# src/genie/agent.py
# The core agent loop — the most important file in the project.
#
# An "agent" is an LLM that can use tools. The loop works like this:
#
#   1. User sends a message  →  append HumanMessage
#   2. Send all messages + tool schemas to the LLM
#   3. LLM replies with text and/or tool calls
#   4. If tool calls → execute each one, append results, go to step 2
#   5. If no tool calls → the response is final, return to the REPL
#
# This explicit loop (rather than a framework like LangGraph) makes it easy
# to see exactly what's happening at each step — important for a learning project.

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from rich.console import Console

from genie.streaming import display_tool_call, display_tool_result, stream_response
from genie.utils import extract_text, truncate

console = Console()

# Safety limit: if the LLM keeps calling tools indefinitely (a bug or prompt
# issue), we stop after this many LLM calls per user message.
MAX_ITERATIONS = 25


class Agent:
    """Stateful agent that maintains conversation history and runs the tool loop.

    Attributes
    ----------
    llm : bound LLM
        The LangChain chat model with tool schemas pre-bound via bind_tools().
    tools : dict[str, BaseTool]
        Name → tool lookup for fast dispatch during tool call execution.
    messages : list
        The full conversation history. Starts with SystemMessage, then grows
        as the conversation progresses. Can be replaced wholesale for session
        resume.
    """

    def __init__(self, llm: BaseChatModel, tools: list[BaseTool], system_prompt: str):
        # Bind tool schemas to the LLM so it knows what tools are available.
        # From this point on, self.llm is the "llm + tools" combo.
        self.llm = llm.bind_tools(tools)

        # Build a name → tool dict for O(1) lookup during dispatch
        self.tools: dict[str, BaseTool] = {t.name: t for t in tools}

        # The conversation history. SystemMessage goes first and stays there.
        # Every run() call appends to this list.
        self.messages: list = [SystemMessage(content=system_prompt)]

    async def run(self, user_input: str) -> None:
        """Process one user message through the full agent loop.

        This is called once per user turn from the REPL. It may trigger
        multiple LLM calls if the model uses tools.

        Parameters
        ----------
        user_input : str
            The raw text the user typed.
        """
        # Append the user's message to the conversation history
        self.messages.append(HumanMessage(content=user_input))

        # The agent loop — runs until the LLM produces a response with no tool calls
        for iteration in range(MAX_ITERATIONS):

            # --- Call the LLM ---
            # stream_response() sends the full message history (including tool schemas
            # via bind_tools) to the LLM and streams tokens to the terminal in real-time.
            try:
                ai_message = await stream_response(self.llm, self.messages)
            except Exception as e:
                # LLM API errors (network, rate limit, bad key, etc.)
                # Don't append anything — the failed call produced no valid message.
                console.print(f"\n[red]LLM error: {type(e).__name__}: {e}[/red]")
                return

            # Append the AI's response to the conversation history
            self.messages.append(ai_message)

            # --- Check for tool calls ---
            # If the LLM didn't request any tools, we're done for this turn.
            if not ai_message.tool_calls:
                break

            # --- Execute each tool call ---
            # The LLM may request multiple tools in a single response.
            # We execute them all before calling the LLM again.
            for tool_call in ai_message.tool_calls:
                name = tool_call["name"]
                args = tool_call["args"]
                call_id = tool_call["id"]

                # Show the user what tool is being called and with what arguments
                display_tool_call(name, args)

                # Execute the tool
                result = await self._execute_tool(name, args)

                # Truncate long results to avoid filling the context window.
                # extract_text handles Anthropic's list-of-blocks content format;
                # plain strings pass through unchanged.
                result = truncate(extract_text(result))

                # Show the (truncated) result to the user
                display_tool_result(name, result)

                # Append the result as a ToolMessage, linked to this tool call
                # by its ID. The LLM uses this ID to match results to requests.
                self.messages.append(
                    ToolMessage(content=result, tool_call_id=call_id)
                )

            # Loop back to call the LLM again with the tool results now in context

        else:
            # We hit MAX_ITERATIONS without the LLM stopping on its own.
            # This is unusual — typically indicates a prompt/model issue.
            console.print(
                f"\n[yellow]Warning: reached maximum of {MAX_ITERATIONS} iterations. "
                "Stopping to prevent an infinite loop.[/yellow]"
            )

    async def _execute_tool(self, name: str, args: dict) -> str:
        """Look up and execute a tool by name, returning its result as a string.

        Handles two error cases gracefully (by returning an error string rather
        than crashing) so the LLM can attempt to self-correct:
          - Unknown tool name: the LLM hallucinated a tool that doesn't exist
          - Tool execution exception: the tool itself raised an error
        """
        # Check the tool exists in our registry
        if name not in self.tools:
            available = ", ".join(self.tools.keys())
            return f"Error: Unknown tool '{name}'. Available tools: {available}"

        tool = self.tools[name]

        try:
            # ainvoke() works for both local @tool functions and MCP tools —
            # the interface is identical regardless of where the tool came from.
            result = await tool.ainvoke(args)
            return extract_text(result)
        except Exception as e:
            # Return the error as a string so the LLM sees what went wrong.
            # Often the LLM will adjust its approach and retry correctly.
            return f"Error executing {name}: {type(e).__name__}: {e}"
