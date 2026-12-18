import uuid
from typing import List, Optional, TypedDict

from dotenv import load_dotenv
from IPython.display import Image, display
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field, ValidationError
from trustcall import create_extractor

load_dotenv()


class UserProfile(TypedDict):
    """User profile schema with typed fields."""

    username: str  # The user's preferred name
    interests: List[str]  # A list of the user's interests


# Typed instance

# vishal_profile: UserProfile = {
#     "username": "Vishal",
#     "interests": ["Walk", "Strength Training"],
# }

# # Initialize the in-memory store
# in_memory_store = InMemoryStore()

# # namespace for the memory to store
# user_id = "1"
# namespace_for_memory = ("memory" , user_id)

# # Save the memory to namespace as key and value
# key = "vishal"
# value = vishal_profile

# in_memory_store.put(namespace_for_memory, key, value)

# prathik_profile: UserProfile = {"username": "Prathik", "interests": ["Food"]}

# key = "prathik"
# value = prathik_profile

# in_memory_store.put(namespace_for_memory, key, value)

# Get all the namespace objects from store
# for memory in in_memory_store.search(("1", "memory")):
#     for key, value in memory.dict().items():
#         print(f"{key} : {value}")

# Get a particular object from store with the key
# vishal_object = in_memory_store.get(("1", "memory"), "vishal")
# for key, value in vishal_object.dict().items():
#     print(f"{key} : {value}")

# Initialize the model
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
# model = ChatGoogleGenerativeAI(model="gemini-4-hydrogen", thinking_level="low")

# Bind the schema to model
model_with_structure = model.with_structured_output(UserProfile)

# Invoke the model to produce structured output that matches  the schema
# structured_output = model_with_structure.invoke(
#     [HumanMessage(content="My name is Vishal, I like to bike.")]
# )
# print(structured_output)

# Chatbot instruction
MODEL_SYSTEM_MESSAGE = """You are a helpful assistant with memory that provides information about the user.
If you have memory for this user, use it to personalize your responses.
Here is the memory (it may be empty) : {memory}"""

# Create new memory from the chat history and any existing memory
CREATE_MEMORY_INSTRUCTION = """Create or update a user profile memory based on the user's chat history.
This will be saved for long-term memory. If there is an existing memory, simply update it.
Here is the existing memory (it may be empty) : {memory}"""


def call_model(state: MessagesState, config: RunnableConfig, store: BaseStore):
    """Load memory from the store and use it to personalize the chatbot's response"""

    # Get the user ID from the config
    user_id = config["configurable"]["user_id"]

    # Retrieve memory from the store
    namespace = ("memory", user_id)
    existing_memory = store.get(namespace, "user_memory")

    # Format the memories for the system prompt
    if existing_memory and existing_memory.value:
        memory_dict = existing_memory.value
        formatted_memory = (
            f"Name : {memory_dict.get('user_name', 'Unknown')}\n"
            f"Interests : {', '.join(memory_dict.get('interests', []))}"
        )
    else:
        formatted_memory = None

    # Format the memory in the system prompt
    system_msg = MODEL_SYSTEM_MESSAGE.format(memory=formatted_memory)

    # Respond using memory as well as the chat history
    response = model.invoke([SystemMessage(content=system_msg)] + state["messages"])

    return {"messages": response}


def write_memory(state: MessagesState, config: RunnableConfig, store: BaseStore):
    """Reflect on the chat history and save a memory to the store."""

    # Get the user ID from the config
    user_id = config["configurable"]["user_id"]

    # Retrieve existing memory from the store
    namespace = ("memory", user_id)
    existing_memory = store.get(namespace, "user_memory")

    # Format the memories for the system prompt
    if existing_memory and existing_memory.value:
        memory_dict = existing_memory.value
        formatted_memory = (
            f"Name : {memory_dict.get('user_name', 'Unknown')}\n"
            f"Interests : {', '.join(memory_dict.get('interests', []))}"
        )
    else:
        formatted_memory = None

    # Format the existing memory in the instruction
    system_msg = CREATE_MEMORY_INSTRUCTION.format(memory=formatted_memory)

    new_memory = model_with_structure.invoke(
        [SystemMessage(content=system_msg)]
        + state["messages"]
        + [
            HumanMessage(
                content="Update the user profile based on the conversation above."
            )
        ]
    )

    # Overwrite the existing user profile memory
    key = "user_memory"
    store.put(namespace, key, new_memory)


# Define the graph

builder = StateGraph(MessagesState)

builder.add_node("call_model", call_model)
builder.add_node("write_memory", write_memory)

builder.add_edge(START, "call_model")
builder.add_edge("call_model", "write_memory")
builder.add_edge("write_memory", END)

# Store for long-term (across-thread) memory
across_thread_memory = InMemoryStore()

# Checkpointer for short-term (within-term) memory
within_thread_memory = MemorySaver()

# Compile the graph with the checkpointer and store
graph = builder.compile(checkpointer=within_thread_memory, store=across_thread_memory)

# graph.get_graph(xray=True).draw_mermaid_png(
#     output_file_path="./structured_output_graph.png"
# )

# We supply a thread ID for short-term (within-thread) memory
# We supply a user ID for long-term (across-thread) memory
# config = {"configurable" : {"thread_id" : "1", "user_id" : "1"}}

# # User input
# input_messages = [HumanMessage(content="Hi, my name is Vishal and I like to walk around my city Surat and try healthy regional street food.")]

# # Run the graph
# for chunk in graph.stream({"messages" : input_messages}, config, stream_mode="values"):
#     if isinstance(chunk["messages"][-1], AIMessage):
#         print(chunk["messages"][-1].content[0]['text'])
#     else :
#         chunk["messages"][-1].pretty_print()


# print(f"\n\n Checking memory dictionary \n\n")

# user_id = "1"
# namespace = ("memory", user_id)
# existing_memory = across_thread_memory.get(namespace, "user_memory")
# print(existing_memory.value)


# Complex Schema


class OutputFormat(BaseModel):
    preference: str
    sentence_preference_revealed: str


class TelegramPreferences(BaseModel):
    preferred_encoding: Optional[List[OutputFormat]] = None
    favorite_telegram_operators: Optional[List[OutputFormat]] = None
    preferred_telegram_paper: Optional[List[OutputFormat]] = None


class MorseCode(BaseModel):
    preferred_key_type: Optional[List[OutputFormat]] = None
    favorite_morse_abbreviations: Optional[List[OutputFormat]] = None


class Semaphore(BaseModel):
    preferred_flag_color: Optional[List[OutputFormat]] = None
    semaphore_skill_level: Optional[List[OutputFormat]] = None


class TrustFallPreferences(BaseModel):
    preferred_fall_height: Optional[List[OutputFormat]] = None
    trust_level: Optional[List[OutputFormat]] = None
    preferred_catching_technique: Optional[List[OutputFormat]] = None


class CommunicationPreferences(BaseModel):
    telegram: TelegramPreferences
    morse_code: MorseCode
    semaphore: Semaphore


class UserPreferences(BaseModel):
    communication_preferences: CommunicationPreferences
    trust_fall_preferences: TrustFallPreferences


class TelegramAndTrustFallPreferences(BaseModel):
    pertinent_user_preferences: UserPreferences


# Bind schema to model
model_with_structure = model.with_structured_output(TelegramAndTrustFallPreferences)

# # Converstion
# conversation = """Operator: How may I assist with your telegram, sir?
# Customer: I need to send a message about our trust fall exercise.
# Operator: Certainly. Morse code or standard encoding?
# Customer: Morse, please. I love using a straight key.
# Operator: Excellent. What's your message?
# Customer: Tell him I'm ready for a higher fall, and I prefer the diamond formation for catching.
# Operator: Done. Shall I use our "Daredevil" paper for this daring message?
# Customer: Perfect! Send it by your fastest carrier pigeon.
# Operator: It'll be there within the hour, sir."""

# # Invoke the model
# try:
#     response = model_with_structure.invoke(f"""Extract the preferences from the following conversation:
#     <convo>
#     {conversation}
#     </convo>""")
#     print(response)
# except ValidationError as e:
#     print(e)


# Conversation
# conversation = [HumanMessage(content="Hi, I'm Vishal."),
#                 AIMessage(content="Nice to meet you, Vishal"),
#                 HumanMessage(content="I really like biking around Surat.")
# ]

# Schema
# class UserProfile(BaseModel):
#     """User profile schema with typed fields"""
#     user_name: str = Field(description="The user's preferred name")
#     interests: List[str] = Field(description="A list of the user's interests")

# Initialize the model
# model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

# trustcall_extractor = create_extractor(
#     model,
#     tools=[UserProfile],
#     tool_choice=["UserProfile"]
# )

# # Instruction
# system_msg = "Extract the user profile from the following conversation"

# # Invoke the extractor
# response = trustcall_extractor.invoke({"messages" : [SystemMessage(content=system_msg)] + conversation})
# print(response)

# for msg in response["messages"]:
#     msg.pretty_print()

# schema = response["responses"]
# print(f" Just the schema : {schema}")

# print(f"Dumping the schema : {schema[0].model_dump()}")


# Update the conversation
# updated_conversation = [HumanMessage(content="Hi, I'm Vishal."),
#                         AIMessage(content="Nice to meet you, Vishal."),
#                         HumanMessage(content="I really like biking around Surat."),
#                         AIMessage(content="Surat is a great city! Where do you go after biking?"),
#                         HumanMessage(content="I really like to go to a bakery after biking."),]

# Update the instruction
# system_msg = f"""Update the memory (JSON doc) to incorporate new information from the following conversation"""

# # Invoke the extractor with the updated instruction and existing profile with the corresponding tool name (UserProfile)
# response = trustcall_extractor.invoke({"messages" : [SystemMessage(content=system_msg)] + updated_conversation},
#                             {"existing" : {"UserProfile" : schema[0].model_dump()}})

# for msg in response["messages"]:
#     msg.pretty_print()

# print(response["response_metadata"])

# updated_schema = response["responses"][0]
# print(f" updated schema prior to dump : {updated_schema}")

# print(f" Performing model dump : {updated_schema.model_dump()} ")

# bound = create_extractor(
#     model,
#     tools=[TelegramAndTrustFallPreferences],
#     tool_choice=["TelegramAndTrustFallPreferences"],
# )

# # Conversation
# conversation = """Operator: How may I assist with your telegram, sir?
# Customer: I need to send a message about our trust fall exercise.
# Operator: Certainly. Morse code or standard encoding?
# Customer: Morse, please. I love using a straight key.
# Operator: Excellent. What's your message?
# Customer: Tell him I'm ready for a higher fall, and I prefer the diamond formation for catching.
# Operator: Done. Shall I use our "Daredevil" paper for this daring message?
# Customer: Perfect! Send it by your fastest carrier pigeon.
# Operator: It'll be there within the hour, sir."""

# response = bound.invoke(
#     f"""Extract the preferences from the following conversation:
#     <convo>
#     {conversation}
#     </convo>
#     """
# )

# # Extract the preferences
# print(f"Extracted preferences : {response["responses"][0]}")


# Initialize the model
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")


# Schema
class UserProfile(BaseModel):
    """Profile of a user"""

    user_name: str = Field(description="The user's preferred name")
    user_location: str = Field(description="The user's location")
    interests: list = Field(description="A list of the user's interests")


# Create the extractor
trustcall_extractor = create_extractor(
    model, tools=[UserProfile], tool_choice=["UserProfile"]
)

# Chatbot instruction
MODEL_SYSTEM_MESSAGE = """You are a helpful assistant with memory that provides information about the user.
If you have memory for this user, use it to personalize the responses.
Here is the memory (it may be empty) : {memory}"""

# Extraction instruction
TRUSTCALL_INSTRUCTION = """Create or update the memory (JSON doc) to incorporate information from the following conversation:"""


def call_model(state: MessagesState, config: RunnableConfig, store: BaseStore):
    """Load memory from the store and use it to personalize the chatbot's response."""

    # Get the user ID from the config
    user_id = config["configurable"]["user_id"]

    # Retrieve memory from the store
    namespace = ("memory", user_id)
    existing_memory = store.get(namespace, "user_memory")

    # Format the memories for the system prompt
    if existing_memory and existing_memory.value:
        memory_dict = existing_memory.value
        formatted_memory = (
            f"Name : {memory_dict.get('user_name', 'Unknown')}\n"
            f"Location: {memory_dict.get('user_location', 'Unknown')}\n"
            f"Interests: {', '.join(memory_dict.get('interests', []))}"
        )
    else:
        formatted_memory = None

    # Format the memory in the system prompt
    system_msg = MODEL_SYSTEM_MESSAGE.format(memory=formatted_memory)

    # Respond using memory as well as the chat history
    response = model.invoke([SystemMessage(content=system_msg)] + state["messages"])

    return {"messages": response}


def write_memory(state: MessagesState, config: RunnableConfig, store: BaseStore):
    """Reflect on the chat history and save a memory to the store."""

    # Get the user ID from the config
    user_id = config["configurable"]["user_id"]

    # Retrieve existing memory from the store
    namespace = ("memory", user_id)
    existing_memory = store.get(namespace, "user_memory")

    # Get the profile as the value from the list, and convert it to a JSON doc
    existing_profile = (
        {"UserProfile": existing_memory.value} if existing_memory else None
    )

    # Invoke the extractor
    response = trustcall_extractor.invoke(
        {
            "messages": [SystemMessage(content=TRUSTCALL_INSTRUCTION)]
            + state["messages"],
            "existing": existing_profile,
        }
    )

    # Get the updated profile as a JSON object
    updated_profile = response["responses"][0].model_dump()

    # Save the updated profile
    key = "user_memory"
    store.put(namespace, key, updated_profile)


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

# Compile the graph with the checkpointer first and store
graph = builder.compile(checkpointer=within_thread_memory, store=across_thread_memory)

# We supply a thread ID for short-term (within-thread) memory
# We supply a user ID for long-term (across-thread) memory
config = {"configurable": {"thread_id": "1", "user_id": "1"}}

# User input
input_messages = [HumanMessage(content="Hi, my name is Vishal")]

# Run the graph
for chunk in graph.stream({"messages": input_messages}, config, stream_mode="values"):
    if isinstance(chunk["messages"][-1], AIMessage):
        print(chunk["messages"][-1].content[0]["text"])
    else:
        chunk["messages"][-1].pretty_print()

# Namespace for the memory to save
user_id = "1"
namespace = ("memory", user_id)
existing_memory = across_thread_memory.get(namespace, "user_memory")

print(f" convert to dict : {existing_memory.dict()}")

print(f"Value of the existing memory :{existing_memory.value}")

# User input

input_messages = [HumanMessage(content="I also enjoy authentic regional healthy food.")]

# Run the graph
for chunk in graph.stream({"messages": input_messages}, config, stream_mode="values"):
    if isinstance(chunk["messages"][-1], AIMessage):
        print(chunk["messages"][-1].content[0]["text"])
    else:
        print(chunk["messages"][-1].content)

# We supply a thread ID for short-term (within-thread) memory
# We supply a user ID for long-term (across-thread) memory
config = {"configurable": {"thread_id": "2", "user_id": "1"}}

# User input
input_messages = [HumanMessage(content="What local food do you recommend for me..?")]

# Run the graph
for chunk in graph.stream({"messages": input_messages}, config, stream_mode="values"):
    if isinstance(chunk["messages"][-1], AIMessage):
        print(chunk["messages"][-1].content[0]["text"])
    else:
        print(chunk["messages"][-1].content)
