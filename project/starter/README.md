# UdaPlay - AI Game Research Agent Project

## Project Overview
UdaPlay is an AI-powered research agent for the video game industry. This project is divided into two main parts that will help you build a sophisticated AI agent capable of answering questions about video games using both local knowledge and web searches.

## Solution Status

Both notebooks are implemented and were run end to end; their saved outputs show the full
retrieve → evaluate → (memory / web search only if needed) → answer process.

| Requirement | Where / how |
|---|---|
| ChromaDB persistent store, collection `udaplay` | Part 1 - `chromadb.PersistentClient(path="chromadb")`, cosine distance, 15 games |
| `retrieve_game`, `evaluate_retrieval`, `game_web_search` tools | Part 2 - `@tool` functions; the judge returns a Pydantic `EvaluationReport` |
| State-machine agent | Part 2 - `UdaPlayAgent` on `lib/state_machine.py` (3 decision points, see below) |
| Conversation state | Runs stored per session in `ShortTermMemory`; follow-ups are rewritten into standalone questions |
| Cited, structured answers | `GameAnswer` (answer, confidence, sources) - web answers cite URLs |
| **Long-term memory (optional Stand Out)** | **Implemented** - see the next section |

`.env.example` (in this folder) lists the variables to put in `.env`. Run Part 1 before Part 2, both from this folder.

## How the Agent Works

```
 user question
      |
      v
 [1] understand_question   rewrites follow-ups ("it", "that") using the chat history
      |
      v
 [2] retrieve              tool: retrieve_game        (top 3 games from ChromaDB)
      |
      v
 [3] evaluate              tool: evaluate_retrieval   (LLM judge: useful? confidence?)
      |
      |-- useful and confidence not low ------------> go to [6] answer
      |
      |-- otherwise
      v
 [4] recall_memory         tool: recall_learned_facts (+ the same judge)
      |
      |-- a remembered fact answers it -------------> go to [6] answer
      |
      |-- otherwise
      v
 [5] web_search            tool: game_web_search      (Tavily, with source URLs)
      |
      v
 [6] answer                structured answer: text + confidence + sources
      |
      |-- answer came from the web, confidence not low
      |       v
      |   [7] remember     tool: save_learned_fact    (saved for next time)
      |       v
      |      end
      |
      |-- otherwise ---------------------------------> end
```

The agent always checks the **local database first** and **evaluates** what it found. Only if that is not good enough does it look in its **long-term memory**, and only if the memory cannot answer either does it use the **web**. There are three decision points:

1. after `evaluate`: results useful and confidence not low → `answer`, otherwise → `recall_memory`
2. after `recall_memory`: a remembered fact answers it → `answer`, otherwise → `web_search`
3. after `answer`: the answer came from the web and confidence is not low → `remember`, otherwise → end

## Long-Term Memory (Stand Out)

**What it does.** The agent *learns* from the web. Whenever it has to search the web and produces a good answer, it saves that fact (question, answer, source URLs, date) so it does not have to search again next time - even after the program is restarted.

**Where it is stored.** In a second collection, `udaplay_learned_facts`, inside the same persistent `chromadb/` folder as the game data (same embedding function). The code is in the Part 2 notebook, section *Long-Term Memory Tools*:

| Piece | Purpose |
|---|---|
| `recall_learned_facts` (tool) | Semantic search over saved facts, ignoring facts older than `MEMORY_MAX_AGE_DAYS` (30) |
| `save_learned_fact` (tool) | Saves a fact; saving the same question again overwrites the old fact (no duplicates) |
| `recall_memory` (state-machine node) | Runs only when the local database could not answer |
| `remember` (state-machine node) | Runs only after a web-based answer whose confidence is not low |

**Safeguards.**
- *Recalled facts are judged, not trusted.* A similar-sounding question is not necessarily the same question, so the same `evaluate_retrieval` LLM judge checks that the remembered answer really covers what is asked.
- *Facts expire* after 30 days, because web facts such as "what is Rockstar working on right now?" go stale.
- *Only good answers are saved* - low-confidence answers and answers without a web source are never stored.

**Notebook flag - important for reviewers.** `RESET_LONG_TERM_MEMORY = True` (in the Part 2 notebook) empties the learned facts at the start of every run. This keeps the demo reproducible: without it, a second run would answer Mortal Kombat X from memory and never show the web fallback. Set it to `False` to keep what the agent learned between runs. The memory lives in `chromadb/`, which is git-ignored.

**Demo in the notebook.** (1) Mortal Kombat X is not in the dataset → web search → the fact is saved. (2) Rockstar "right now" → memory is consulted, the judge rejects the unrelated Mortal Kombat X fact, the web is used. (3) A **brand-new agent object** (simulated restart) is asked the Mortal Kombat X question again, worded differently ("Can I play Mortal Kombat X on a PS5?") → answered from long-term memory, no web search, original source URLs cited.

## Example Queries (saved in the Part 2 notebook outputs)

| Query | Source of the answer |
|---|---|
| When was Pokémon Gold and Silver released? | Local database |
| And who published it? (follow-up, uses conversation memory) | Local database |
| Which one was the first 3D platformer Mario game? | Local database |
| Was Mortal Kombat X released for PlayStation 5? | Web search (cited URLs), then saved to memory |
| What is Rockstar Games working on right now? | Web search (cited URLs), then saved to memory |
| Can I play Mortal Kombat X on a PS5? (new agent, rephrased) | Long-term memory (original URLs cited, no web search) |

## Project Structure

### Part 1: Offline RAG (Retrieval-Augmented Generation)
In this part, you'll build a Vector Database using ChromaDB to store and retrieve video game information efficiently.

Key tasks:
- Set up ChromaDB as a persistent client
- Create a collection with appropriate embedding functions
- Process and index game data from JSON files
- Each game document contains:
  - Name
  - Platform
  - Genre
  - Publisher
  - Description
  - Year of Release

### Part 2: AI Agent Development
Build an intelligent agent that combines local knowledge with web search capabilities.

The agent will have the following capabilities:
1. Answer questions using internal knowledge (RAG)
2. Search the web when needed
3. Maintain conversation state
4. Return structured outputs
5. Store useful information for future use *(implemented as persistent long-term memory)*

Required Tools to Implement:
1. `retrieve_game`: Search the vector database for game information
2. `evaluate_retrieval`: Assess the quality of retrieved results
3. `game_web_search`: Perform web searches for additional information

## Requirements

### Environment Setup
Create a `.env` file in `project/starter` (copy `.env.example` from the repo root) with:
```
OPENAI_API_KEY="voc-..."          # the voc- key from the classroom's Cloud Resources panel
OPENAI_BASE_URL="https://openai.vocareum.com/v1"
TAVILY_API_KEY="tvly-..."
```
The file must be named exactly `.env`.

### Project Dependencies
- Python 3.11+ (the Udacity workspace runs 3.13)
- `pip install -r requirements.txt` installs ChromaDB, OpenAI, Pydantic, python-dotenv, Tavily and pdfplumber
- The `pysqlite3` cell at the top of each notebook is only for the Udacity workspace; locally it does nothing

### Directory Structure
```
project/
├── starter/
│   ├── games/           # JSON files with game data
│   ├── lib/             # Custom library implementations
│   │   ├── llm.py       # LLM abstractions
│   │   ├── messages.py  # Message handling
│   │   ├── ...
│   │   └── tooling.py   # Tool implementations
│   ├── Udaplay_01_starter_project.ipynb  # Part 1 implementation
│   └── Udaplay_02_starter_project.ipynb  # Part 2 implementation
```

## Getting Started

1. Create and activate a virtual environment
2. `pip install -r requirements.txt`
3. Set up your `.env` file in `project/starter`
4. Run both notebooks from `project/starter`, in order:
   - Part 1 builds the vector database in `chromadb/` with a collection named `udaplay`
   - Part 2 loads that same path and collection, so keep both names and the embedding function unchanged, and don't delete `chromadb/`

## Testing Your Implementation

After completing both parts, test your agent with questions like:
- "When was Pokémon Gold and Silver released?"
- "Which one was the first 3D platformer Mario game?"
- "Was Mortal Kombat X released for PlayStation 5?"

## Advanced Features (Stand Out, optional)

After completing the basic implementation, you can enhance your agent with:
- Long-term memory that persists across sessions *(done - implemented with its own persistent ChromaDB collection rather than `lib/memory.py`'s `LongTermMemory`, because the `VectorStoreManager` it relies on builds its embedding function without the Vocareum `base_url`)*
- Additional tools and capabilities

## Notes
- Make sure to implement proper error handling
- Follow best practices for API key management
- Document your code thoroughly
- Test your implementation with various types of queries
