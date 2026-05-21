import os
import re
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import faiss
except Exception:
    faiss = None

try:
    from neo4j import GraphDatabase
except Exception:
    GraphDatabase = None


class WorkingMemory:
    """
    Short-term memory in Python process.
    This is fast but resets when the app restarts.
    """

    def __init__(self):
        self.data = {
            "current_speaker": None,
            "recent_topics": [],
            "active_tasks": [],
            "last_user_text": None,
            "last_updated": None,
        }

    def update(self, speaker: str, text: str):
        self.data["current_speaker"] = speaker
        self.data["last_user_text"] = text
        self.data["last_updated"] = datetime.now().isoformat()

        topics = self.extract_simple_topics(text)

        for topic in topics:
            if topic not in self.data["recent_topics"]:
                self.data["recent_topics"].append(topic)

        self.data["recent_topics"] = self.data["recent_topics"][-20:]

        if self.has_task_mention(text):
            self.data["active_tasks"].append({
                "text": text,
                "timestamp": datetime.now().isoformat(),
            })

            self.data["active_tasks"] = self.data["active_tasks"][-20:]

    def get_context(self) -> str:
        return json.dumps(self.data, indent=2)

    def extract_simple_topics(self, text: str) -> List[str]:
        keywords = [
            "knowledge graph",
            "memory agent",
            "laptop memory agent",
            "transcription",
            "speaker detection",
            "speaker identification",
            "neo4j",
            "faiss",
            "semantic memory",
            "episodic memory",
            "working memory",
            "emotion",
            "llm",
            "robot",
            "pepper",
            "dashboard",
            "openai",
            "whisper",
            "rag",
            "vector search",
        ]

        lower = text.lower()
        found = []

        for keyword in keywords:
            if keyword in lower:
                found.append(keyword)

        return found

    def has_task_mention(self, text: str) -> bool:
        task_patterns = [
            r"\bneed to\b",
            r"\btrying to\b",
            r"\bworking on\b",
            r"\bimplement\b",
            r"\bbuild\b",
            r"\bcreate\b",
            r"\bnext part\b",
            r"\bremember\b",
            r"\bstore\b",
            r"\bfix\b",
            r"\bdevelop\b",
            r"\btest\b",
            r"\bdebug\b",
        ]

        lower = text.lower()

        return any(re.search(pattern, lower) for pattern in task_patterns)


class ImportanceScorer:
    """
    Importance score:
    score = emotion_intensity * 0.3 + novelty * 0.4 + task_mention * 0.3
    """

    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold

    def score(
        self,
        text: str,
        emotion_label: str = "neutral",
        emotion_score: float = 0.0,
        novelty: float = 0.5,
    ) -> Dict[str, Any]:
        emotion_intensity = self._emotion_intensity(
            label=emotion_label,
            score=emotion_score,
        )

        task_mention = self._task_score(text)

        final_score = (
            emotion_intensity * 0.3
            + novelty * 0.4
            + task_mention * 0.3
        )

        return {
            "score": round(final_score, 4),
            "store": final_score >= self.threshold,
            "emotion_intensity": round(emotion_intensity, 4),
            "novelty": round(novelty, 4),
            "task_mention": round(task_mention, 4),
            "threshold": self.threshold,
        }

    def _emotion_intensity(self, label: str, score: float) -> float:
        if not label:
            return 0.0

        if label.lower() == "neutral":
            return 0.0

        try:
            return min(max(float(score), 0.0), 1.0)
        except Exception:
            return 0.0

    def _task_score(self, text: str) -> float:
        lower = text.lower()

        task_keywords = [
            "need",
            "todo",
            "to do",
            "working on",
            "trying to",
            "implement",
            "build",
            "create",
            "fix",
            "next part",
            "knowledge graph",
            "memory",
            "project",
            "store",
            "remember",
            "important",
            "deadline",
            "develop",
            "debug",
            "test",
        ]

        return 1.0 if any(keyword in lower for keyword in task_keywords) else 0.0


class SemanticMemoryFAISS:
    """
    Semantic memory using FAISS + OpenAI embeddings.
    Stores important transcript chunks and retrieves similar memories.
    """

    def __init__(
        self,
        index_path: str = "memory_faiss.index",
        store_path: str = "memory_store.jsonl",
        embedding_model: str = "text-embedding-3-small",
    ):
        from openai import OpenAI

        self.index_path = Path(index_path)
        self.store_path = Path(store_path)
        self.embedding_model = embedding_model

        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            timeout=20.0,
        )

        self.dim = 1536
        self.records: List[Dict[str, Any]] = []

        if faiss is None:
            self.index = None
            print("[memory] FAISS not available. Semantic memory disabled.")
        else:
            self.index = faiss.IndexFlatIP(self.dim)

        self._load()

    def _embed(self, text: str) -> Optional[np.ndarray]:
        if not os.environ.get("OPENAI_API_KEY"):
            print("[memory] OPENAI_API_KEY missing. Embedding skipped.")
            return None

        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )

        vec = np.array(response.data[0].embedding, dtype="float32")

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        return vec.reshape(1, -1)

    def _load(self):
        if self.store_path.exists():
            with self.store_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.records.append(json.loads(line))

        if self.index_path.exists() and faiss is not None:
            try:
                self.index = faiss.read_index(str(self.index_path))
                print(f"[memory] Loaded FAISS index with {self.index.ntotal} records")
            except Exception as e:
                print(f"[memory] Failed to load FAISS index: {e}")
                self.index = faiss.IndexFlatIP(self.dim)

    def _save_index(self):
        if self.index is not None and faiss is not None:
            faiss.write_index(self.index, str(self.index_path))

    def add(self, record: Dict[str, Any]):
        if self.index is None:
            return

        text = record.get("text", "")

        if not text.strip():
            return

        vector = self._embed(text)

        if vector is None:
            return

        self.index.add(vector)
        self.records.append(record)

        with self.store_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._save_index()

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.index is None:
            return []

        if self.index.ntotal == 0:
            return []

        q = self._embed(query)

        if q is None:
            return []

        scores, ids = self.index.search(q, min(top_k, self.index.ntotal))

        results = []

        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue

            if idx >= len(self.records):
                continue

            record = dict(self.records[idx])
            record["similarity"] = float(score)
            results.append(record)

        return results

    def novelty(self, text: str) -> float:
        """
        Novelty = 1 - best similarity.
        If memory is empty, novelty = 1.
        """

        results = self.search(text, top_k=1)

        if not results:
            return 1.0

        best_similarity = results[0].get("similarity", 0.0)

        return max(0.0, min(1.0, 1.0 - best_similarity))


class EpisodicMemoryNeo4j:
    """
    Neo4j episodic memory.

    Main schema:
    (:Person {name})-[:INTERESTED_IN]->(:Topic)
    (:Person)-[:HAD_EXPERIENCE {date, emotion}]->(:Event)
    (:Project)-[:USES]->(:Technology)
    (:Project)-[:HAS_GOAL]->(:Goal)
    (:Project)-[:HAS_ISSUE]->(:Issue)
    """

    def __init__(self):
        self.uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
        self.user = os.environ.get("NEO4J_USER", "neo4j")
        self.password = os.environ.get("NEO4J_PASSWORD")

        self.driver = None

        if GraphDatabase is None:
            print("[memory] neo4j package not installed. Neo4j memory disabled.")
            return

        if not self.password:
            print("[memory] NEO4J_PASSWORD not set. Neo4j memory disabled.")
            return

        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
            )

            self._create_constraints()
            print("[memory] Neo4j connected")

        except Exception as e:
            print(f"[memory] Neo4j unavailable: {e}")
            self.driver = None

    def _create_constraints(self):
        if not self.driver:
            return

        queries = [
            "CREATE CONSTRAINT person_name IF NOT EXISTS FOR (p:Person) REQUIRE p.name IS UNIQUE",
            "CREATE CONSTRAINT topic_name IF NOT EXISTS FOR (t:Topic) REQUIRE t.name IS UNIQUE",
            "CREATE CONSTRAINT project_name IF NOT EXISTS FOR (p:Project) REQUIRE p.name IS UNIQUE",
            "CREATE CONSTRAINT technology_name IF NOT EXISTS FOR (t:Technology) REQUIRE t.name IS UNIQUE",
            "CREATE CONSTRAINT goal_name IF NOT EXISTS FOR (g:Goal) REQUIRE g.name IS UNIQUE",
            "CREATE CONSTRAINT issue_name IF NOT EXISTS FOR (i:Issue) REQUIRE i.name IS UNIQUE",
            "CREATE CONSTRAINT event_id IF NOT EXISTS FOR (e:Event) REQUIRE e.id IS UNIQUE",
        ]

        with self.driver.session() as session:
            for query in queries:
                session.run(query)

    def store_event(
        self,
        speaker: str,
        text: str,
        emotion_label: str,
        emotion_score: float,
        importance: Dict[str, Any],
        extracted: Optional[Dict[str, Any]] = None,
    ):
        if not self.driver:
            return

        event_id = f"event_{int(time.time() * 1000)}"
        timestamp = datetime.now().isoformat()

        extracted = extracted or {}

        topics = extracted.get("topics", [])
        facts = extracted.get("facts", [])
        entities = extracted.get("entities", [])
        relationships = extracted.get("relationships", [])
        events = extracted.get("events", [])

        with self.driver.session() as session:
            session.run(
                """
                MERGE (p:Person {name: $speaker})
                SET p.updated_at = $timestamp

                CREATE (e:Event {
                    id: $event_id,
                    text: $text,
                    timestamp: $timestamp,
                    emotion: $emotion_label,
                    emotion_score: $emotion_score,
                    importance_score: $importance_score
                })

                MERGE (p)-[:HAD_EXPERIENCE {
                    date: $timestamp,
                    emotion: $emotion_label,
                    importance_score: $importance_score
                }]->(e)
                """,
                speaker=speaker,
                event_id=event_id,
                text=text,
                timestamp=timestamp,
                emotion_label=emotion_label,
                emotion_score=float(emotion_score),
                importance_score=float(importance["score"]),
            )

            for topic in topics:
                session.run(
                    """
                    MERGE (p:Person {name: $speaker})
                    MERGE (t:Topic {name: $topic})
                    SET t.updated_at = $timestamp
                    MERGE (p)-[:INTERESTED_IN]->(t)
                    """,
                    speaker=speaker,
                    topic=topic,
                    timestamp=timestamp,
                )

            for fact in facts:
                session.run(
                    """
                    MATCH (e:Event {id: $event_id})
                    CREATE (f:Fact {
                        text: $fact,
                        timestamp: $timestamp
                    })
                    MERGE (e)-[:HAS_FACT]->(f)
                    """,
                    event_id=event_id,
                    fact=fact,
                    timestamp=timestamp,
                )

            for entity in entities:
                name = entity.get("name")
                entity_type = entity.get("type", "Topic")

                if not name:
                    continue

                safe_label = self._safe_label(entity_type)

                session.run(
                    f"""
                    MERGE (n:{safe_label} {{name: $name}})
                    SET n.updated_at = $timestamp
                    """,
                    name=name,
                    timestamp=timestamp,
                )

            for relationship in relationships:
                source = relationship.get("source")
                relation = relationship.get("relation")
                target = relationship.get("target")
                props = relationship.get("properties", {})

                if not source or not relation or not target:
                    continue

                safe_relation = self._safe_relationship(relation)

                session.run(
                    f"""
                    MERGE (s:Entity {{name: $source}})
                    MERGE (t:Entity {{name: $target}})
                    MERGE (s)-[r:{safe_relation}]->(t)
                    SET r.timestamp = $timestamp,
                        r.properties = $properties
                    """,
                    source=source,
                    target=target,
                    timestamp=timestamp,
                    properties=json.dumps(props),
                )

            for event in events:
                name = event.get("name")
                description = event.get("description", "")

                if not name:
                    continue

                child_event_id = f"event_{int(time.time() * 1000)}_{abs(hash(name))}"

                session.run(
                    """
                    CREATE (ev:Event {
                        id: $child_event_id,
                        name: $name,
                        description: $description,
                        timestamp: $timestamp,
                        emotion: $emotion_label
                    })

                    MATCH (parent:Event {id: $event_id})
                    MERGE (parent)-[:HAS_SUB_EVENT]->(ev)
                    """,
                    child_event_id=child_event_id,
                    name=name,
                    description=description,
                    timestamp=timestamp,
                    emotion_label=emotion_label,
                    event_id=event_id,
                )

    def _safe_label(self, label: str) -> str:
        allowed = {
            "Person",
            "Project",
            "Tool",
            "Technology",
            "Topic",
            "Event",
            "Goal",
            "Issue",
            "Organization",
        }

        if label in allowed:
            return label

        return "Topic"

    def _safe_relationship(self, relation: str) -> str:
        relation = relation.upper().strip()
        relation = re.sub(r"[^A-Z0-9_]", "_", relation)

        if not relation:
            return "RELATED_TO"

        return relation


class MemoryLayer:
    """
    Complete Phase 2 memory layer.

    Combines:
    - working memory
    - episodic memory in Neo4j
    - semantic memory in FAISS
    - JSONL full transcript history
    - importance scoring
    - structured memory extraction
    """

    def __init__(
        self,
        llm=None,
        default_speaker: str = "Sarthak",
        threshold: float = 0.45,
    ):
        self.llm = llm
        self.default_speaker = default_speaker

        self.working = WorkingMemory()
        self.scorer = ImportanceScorer(threshold=threshold)
        self.semantic = SemanticMemoryFAISS()
        self.episodic = EpisodicMemoryNeo4j()

    def process_turn(
        self,
        speaker: str,
        text: str,
        emotion_label: str = "neutral",
        emotion_score: float = 0.0,
    ) -> Dict[str, Any]:
        speaker = speaker or self.default_speaker
        timestamp = datetime.now().isoformat()

        self.working.update(
            speaker=speaker,
            text=text,
        )

        novelty = self.semantic.novelty(text)

        importance = self.scorer.score(
            text=text,
            emotion_label=emotion_label,
            emotion_score=emotion_score,
            novelty=novelty,
        )

        record = {
            "timestamp": timestamp,
            "speaker": speaker,
            "role": "user",
            "text": text,
            "emotion_label": emotion_label,
            "emotion_score": emotion_score,
            "importance": importance,
        }

        self._append_jsonl("conversation_history.jsonl", record)

        if importance["store"]:
            extracted = self.extract_memory(
                text=text,
                speaker=speaker,
                emotion_label=emotion_label,
                emotion_score=emotion_score,
            )

            semantic_record = dict(record)
            semantic_record["extracted"] = extracted

            self.semantic.add(semantic_record)

            self.episodic.store_event(
                speaker=speaker,
                text=text,
                emotion_label=emotion_label,
                emotion_score=emotion_score,
                importance=importance,
                extracted=extracted,
            )

        return importance

    def save_assistant_turn(self, text: str):
        record = {
            "timestamp": datetime.now().isoformat(),
            "speaker": "assistant",
            "role": "assistant",
            "text": text,
        }

        self._append_jsonl("conversation_history.jsonl", record)

    def extract_memory(
        self,
        text: str,
        speaker: str = "Sarthak",
        emotion_label: str = "neutral",
        emotion_score: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Uses a complex LLM prompt to extract structured memory.
        Falls back to simple extraction if the LLM fails.
        """

        fallback = {
            "should_store": True,
            "memory_type": ["semantic"],
            "importance_reason": "Fallback extraction used.",
            "topics": self.working.extract_simple_topics(text),
            "facts": [text],
            "entities": [],
            "relationships": [],
            "events": [],
        }

        if not self.llm:
            return fallback

        system_prompt = """
You are the internal memory extraction engine for a humanoid robot memory system.

Your job is NOT to reply to the user.
Your job is to convert a transcript into structured memory for:
1. working memory
2. episodic memory
3. semantic memory
4. a knowledge graph

You must return ONLY valid JSON.
Do not include markdown.
Do not include explanations.
Do not include natural language outside JSON.

Memory rules:
- Extract only meaningful, durable information.
- Ignore filler phrases such as "hello", "can you hear me", "testing", unless they reveal a task or project state.
- Prefer project facts, user goals, tasks, preferences, names, tools, systems, locations, problems, plans, deadlines, and experiences.
- If the user mentions what they are building or trying to do, store it.
- If the user mentions a person, project, tool, dataset, organization, or topic, extract it as an entity.
- If the transcript contains an event, create an event with timestamp_unknown if no date is given.
- Do not hallucinate facts not present in the transcript.
- Use concise relationship labels in snake_case.

Knowledge graph schema examples:
(:Person {name})-[:INTERESTED_IN]->(:Topic)
(:Person {name})-[:WORKING_ON]->(:Project)
(:Person {name})-[:USES]->(:Tool)
(:Person {name})-[:HAD_EXPERIENCE {date, emotion}]->(:Event)
(:Project {name})-[:USES]->(:Technology)
(:Project {name})-[:HAS_GOAL]->(:Goal)
(:Project {name})-[:HAS_ISSUE]->(:Issue)

Importance scoring hints:
- task_mention is high if the user says: working on, trying to, need to, implement, build, fix, remember, store.
- novelty is high if the information seems new or specific.
- emotion_intensity is high when non-neutral emotion is present.
"""

        user_prompt = f"""
Speaker: {speaker}
Emotion label: {emotion_label}
Emotion score: {emotion_score}

Transcript:
{text}

Return JSON using this exact schema:

{{
  "should_store": true,
  "memory_type": ["working", "episodic", "semantic"],
  "importance_reason": "short reason",
  "topics": ["topic1", "topic2"],
  "facts": ["fact1", "fact2"],
  "entities": [
    {{
      "name": "entity name",
      "type": "Person | Project | Tool | Technology | Topic | Event | Goal | Issue | Organization"
    }}
  ],
  "relationships": [
    {{
      "source": "source entity",
      "relation": "RELATIONSHIP_IN_SNAKE_CASE",
      "target": "target entity",
      "properties": {{
        "date": "timestamp_unknown",
        "emotion": "{emotion_label}"
      }}
    }}
  ],
  "events": [
    {{
      "name": "short event name",
      "description": "what happened",
      "speaker": "{speaker}",
      "date": "timestamp_unknown",
      "emotion": "{emotion_label}"
    }}
  ]
}}
"""

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        try:
            raw = self.llm.chat_once(messages)
            parsed = json.loads(raw)

            return {
                "should_store": parsed.get("should_store", True),
                "memory_type": parsed.get("memory_type", ["semantic"]),
                "importance_reason": parsed.get("importance_reason", ""),
                "topics": parsed.get("topics", []),
                "facts": parsed.get("facts", []),
                "entities": parsed.get("entities", []),
                "relationships": parsed.get("relationships", []),
                "events": parsed.get("events", []),
            }

        except Exception as e:
            print(f"[memory] extraction failed: {e}")
            return fallback

    def retrieve_context(self, query: str, top_k: int = 5) -> str:
        semantic_results = self.semantic.search(query, top_k=top_k)

        lines = []

        lines.append("Working memory:")
        lines.append(self.working.get_context())

        if semantic_results:
            lines.append("\nRelevant long-term memories:")

            for item in semantic_results:
                speaker = item.get("speaker", "unknown")
                text = item.get("text", "")
                ts = item.get("timestamp", "")
                score = item.get("similarity", 0.0)

                lines.append(
                    f"- [{ts}] {speaker}: {text} "
                    f"(similarity={score:.3f})"
                )

        return "\n".join(lines)

    def _append_jsonl(self, path: str, record: Dict[str, Any]):
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")