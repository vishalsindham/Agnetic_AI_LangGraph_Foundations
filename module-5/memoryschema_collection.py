import uuid

from dotenv import load_dotenv
from IPython.display import Image, display
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    merge_message_runs,
)
from langchain_core.runnables.config import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field
from trustcall import create_extractor

load_dotenv()


class Memory(BaseModel):
    content: str = Field(
        description="The main content of the memory. For example: User expressed interest in learning about French."
    )


class MemoryCollection(BaseModel):
    memories: list[Memory] = Field(description="A list of memories about the user.")


# Initialize the model
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

# Bind schema to model
model_with_structure = model.with_structured_output(MemoryCollection)

# Invoke the model to produce structured output that matches the schema
# memory_collection = model_with_structure.invoke(
#     [HumanMessage("My name is Vishal, I like to bike.")]
# )
# print(memory_collection.memories)

# We can use model_dump() to serialize a Pydantic model instance into a Python dictionary
# print(memory_collection.memories[0].model_dump())

# Save dictionary representation of each memory to the store
# Initialize the in-memory store
in_memory_store = InMemoryStore()

# # Namespace for the memory to save
# user_id = "1"
# namespace_for_memory = ("memory", user_id)

# # Save a memory to namespace as key and value
# for i in range(len(memory_collection.memories)):
#     key = str(uuid.uuid4())
#     value = memory_collection.memories[i].model_dump()
#     in_memory_store.put(namespace_for_memory, key, value)


# # Search
# for mem in in_memory_store.search(namespace_for_memory):
#     print(mem.dict())


# Create the extractor
trustcall_extractor = create_extractor(
    model, tools=[Memory], tool_choice="Memory", enable_inserts=True
)

# # Instruction
# instruction = """Extract memories from the following conversation:"""

# # Conversation
# conversation = [HumanMessage(content="Hi, I'm Vishal."),
#                 AIMessage(content="Nice to meet you, Vishal."),
#                 HumanMessage(content="This morning I had a nice bike ride in San Francisco.")]

# # Invoke the extractor
# response = trustcall_extractor.invoke({"messages" : [SystemMessage(content=instruction)] + conversation})

# # Messages contain the tool calls
# for msg in response["messages"]:
#     msg.pretty_print()

# # Responses contain the memories that adhere to the schema
# for mem in response["responses"]:
#     print(mem)

# # Metadata contains the tool call
# for m in response["response_metadata"]:
#     print(m)

# # Update the conversation
# updated_conversation = [AIMessage(content="That's great, did you do after?"),
#                         HumanMessage(content="I went to Tartine and ate a croissant."),
#                         AIMessage(content="What else is on your mind?"),
#                         HumanMessage(content="I was thinking about my Japan, and going back this winter!"),]

# # Update the instruction
# system_msg = """Update existing memories and create new ones based on the following conversation:"""

# # We'll save existing memories, giving them an ID, key (tool name), and value
# tool_name = "Memory"
# existing_memories = [ (str(i), tool_name, memory.model_dump()) for i, memory in enumerate(response["responses"])] if response["responses"] else None

# print(f"Printing existing memories \n {existing_memories}")

# # Invoke the extractor with out updated conversation and existing memories
# response = trustcall_extractor.invoke({"messages" : updated_conversation, "existing": existing_memories})

# # Messages from the model indicate two tool calls were made
# for msg in response["messages"]:
#     msg.pretty_print()

# for resps in response["responses"]:
#     print(resps)

# # Metadata contains the tool call
# for rm in response["response_metadata"]:
#     print(rm)


print(f"Chatbot with collection schema updating :")

# Create the Trustcall extractor
trustcall_extractor = create_extractor(
    model,
    tools=[Memory],
    tool_choice="Memory",
    # This allows the extractor to insert new memories
    enable_inserts=True,
)

# Chatbot instruction
MODEL_SYSTEM_MESSAGE = """You are a helpful chatbot. You are designed to be a companion to a user. 

You have a long term memory which keeps track of information you learn about the user over time.

Current Memory (may include updated memories from this conversation): 

{memory}"""

# Trustcall instruction
TRUSTCALL_INSTRUCTION = """Reflect on following interaction. 

Use the provided tools to retain any necessary memories about the user. 

Use parallel tool calling to handle updates and insertions simultaneously:"""


def call_model(state: MessagesState, config: RunnableConfig, store: BaseStore):
    """Load memories from the store and use them to personalize the chatbot's response."""

    # Get the user ID from the config
    user_id = config["configurable"]["user_id"]

    # retrieve memory from the store
    namespace = ("memory", user_id)
    memories = store.search(namespace)

    # Format the memories for the system prompt
    info = "\n".join(f"- {mem.value['content']}" for mem in memories)
    system_msg = MODEL_SYSTEM_MESSAGE.format(memory=info)

    # Respond using memory as well as the chat history
    response = model.invoke([SystemMessage(content=system_msg)] + state["messages"])

    return {"messages": response}


def write_memory(state: MessagesState, config: RunnableConfig, store: BaseStore):
    """Reflect on the chat history and update the memory collection."""

    # Get the user ID from the config
    user_id = config["configurable"]["user_id"]

    # Define the namespace for the memories
    namespace = ("memories", user_id)

    # Retrieve the most recent memories for context
    existing_items = store.search(namespace)

    # Format the existing memories for the Trustcall extractor
    tool_name = "Memory"
    existing_memories = (
        [
            (existing_item.key, tool_name, existing_item.value)
            for existing_item in existing_items
        ]
        if existing_items
        else None
    )

    # Merge the chat history and the instruction
    updated_messages = list(
        merge_message_runs(
            messages=[SystemMessage(content=TRUSTCALL_INSTRUCTION)] + state["messages"]
        )
    )

    # Invoke the extractor
    response = trustcall_extractor.invoke(
        {"messages": updated_messages, "existing": existing_memories}
    )

    # Save the memories from the Trustcall to the store
    for r, rmeta in zip(response["responses"], response["response_metadata"]):
        store.put(
            namespace,
            rmeta.get("json_doc_id", uuid.uuid4()),
            r.model_dump(mode="json"),
        )


# Define the graph

builder = StateGraph(MessagesState)

builder.add_node("call_model", call_model)
builder.add_node("write_memory", write_memory)

builder.add_edge(START, "call_model")
builder.add_edge("call_model", "write_memory")
builder.add_edge("write_memory", END)

# Store for long-term (across-thread) memory
across_thread_memory = InMemoryStore()

# Checkpointer for short-term (within-thread) memory
within_thread_memory = MemorySaver()

# Compile the graph with the checkpointer and store
graph = builder.compile(checkpointer=within_thread_memory, store=across_thread_memory)

# graph.get_graph(xray=True).draw_mermaid_png(output_file_path="./schema_collection.png")

# We supply a thread ID for short-term (within-thread) memory
# We supply a user ID for long-term (across-thread) memory
config = {"configurable": {"thread_id": "1", "user_id": "1"}}

# User input
input_messages = [HumanMessage(content="Hi, my name is Vishal.")]


# Run the graph
def stream_graph(input_msgs):
    for chunk in graph.stream(
        {"messages": input_messages}, config, stream_mode="values"
    ):
        if isinstance(chunk["messages"][-1], AIMessage):
            print(f" AI : {chunk["messages"][-1].content[0]['text']}")
        else:
            print(f"User :  {chunk["messages"][-1].content}")


stream_graph(input_messages)

input_messages = [HumanMessage(content="I like to bike around San Francisco")]

stream_graph(input_messages)

# Namespace for the memory to save
user_id = "1"
namespace = ("memories", user_id)
memories = across_thread_memory.search(namespace)
for mem in memories:
    print(mem.dict())

# User input
input_messages = [HumanMessage(content="I also enjoy going to bakeries")]

# Run the graph
stream_graph(input_messages)

print(f"Streaming the graph with new thread : \n\n")

config = {"configurable": {"thread_id": "2", "user_id": "1"}}

input_messages = [HumanMessage(content="What bakeries do you recommend for me ..?")]

stream_graph(input_messages)
