import os
import time
import json
from datetime import datetime
from typing import Dict, Any, Optional

from neo4j import GraphDatabase


class EpisodicMemoryNeo4j:
    """
    Episodic memory stores timestamped experiences.

    Example graph:

    (:Person {name: "Sarthak"})
        -[:HAD_EXPERIENCE {date, emotion, importance_score}]->
    (:Event {
        id,
        text,
        timestamp,
        emotion,
        importance_score
    })

    Extra:
    (:Person)-[:INTERESTED_IN]->(:Topic)
    (:Project)-[:USES]->(:Technology)
    (:Event)-[:HAS_FACT]->(:Fact)
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ):
        self.uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.environ.get("NEO4J_USER", "neo4j")
        self.password = password or os.environ.get("NEO4J_PASSWORD")

        if not self.password:
            raise ValueError("NEO4J_PASSWORD is not set.")

        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.user, self.password),
        )

        self.create_constraints()

    def close(self):
        if self.driver:
            self.driver.close()

    def create_constraints(self):
        """
        Creates uniqueness constraints.
        Run once at startup.
        """
        queries = [
            """
            CREATE CONSTRAINT person_name IF NOT EXISTS
            FOR (p:Person)
            REQUIRE p.name IS UNIQUE
            """,
            """
            CREATE CONSTRAINT topic_name IF NOT EXISTS
            FOR (t:Topic)
            REQUIRE t.name IS UNIQUE
            """,
            """
            CREATE CONSTRAINT project_name IF NOT EXISTS
            FOR (p:Project)
            REQUIRE p.name IS UNIQUE
            """,
            """
            CREATE CONSTRAINT technology_name IF NOT EXISTS
            FOR (t:Technology)
            REQUIRE t.name IS UNIQUE
            """,
            """
            CREATE CONSTRAINT event_id IF NOT EXISTS
            FOR (e:Event)
            REQUIRE e.id IS UNIQUE
            """,
        ]

        with self.driver.session() as session:
            for query in queries:
                session.run(query)

    def store_experience(
        self,
        speaker: str,
        text: str,
        emotion_label: str = "neutral",
        emotion_score: float = 0.0,
        importance_score: float = 0.0,
        extracted: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Stores one user transcript as an episodic memory event.
        """

        extracted = extracted or {}

        event_id = f"event_{int(time.time() * 1000)}"
        timestamp = datetime.now().isoformat()

        topics = extracted.get("topics", [])
        facts = extracted.get("facts", [])
        entities = extracted.get("entities", [])
        relationships = extracted.get("relationships", [])

        with self.driver.session() as session:
            # Main Person -> Event memory
            session.run(
                """
                MERGE (p:Person {name: $speaker})
                SET p.updated_at = $timestamp,
                    p.created_at = coalesce(p.created_at, $timestamp)

                CREATE (e:Event {
                    id: $event_id,
                    text: $text,
                    timestamp: $timestamp,
                    emotion: $emotion_label,
                    emotion_score: $emotion_score,
                    importance_score: $importance_score
                })

                MERGE (p)-[r:HAD_EXPERIENCE]->(e)
                SET r.date = $timestamp,
                    r.emotion = $emotion_label,
                    r.emotion_score = $emotion_score,
                    r.importance_score = $importance_score,
                    r.created_at = $timestamp
                """,
                speaker=speaker,
                event_id=event_id,
                text=text,
                timestamp=timestamp,
                emotion_label=emotion_label,
                emotion_score=float(emotion_score),
                importance_score=float(importance_score),
            )

            # Person -> Topic
            for topic in topics:
                session.run(
                    """
                    MERGE (p:Person {name: $speaker})
                    MERGE (t:Topic {name: $topic})
                    SET t.updated_at = $timestamp,
                        t.created_at = coalesce(t.created_at, $timestamp)

                    MERGE (p)-[r:INTERESTED_IN]->(t)
                    SET r.updated_at = $timestamp,
                        r.created_at = coalesce(r.created_at, $timestamp)
                    """,
                    speaker=speaker,
                    topic=topic,
                    timestamp=timestamp,
                )

            # Event -> Fact
            for fact in facts:
                fact_id = f"fact_{abs(hash(fact))}"

                session.run(
                    """
                    MATCH (e:Event {id: $event_id})
                    MERGE (f:Fact {id: $fact_id})
                    SET f.text = $fact,
                        f.timestamp = $timestamp,
                        f.updated_at = $timestamp,
                        f.created_at = coalesce(f.created_at, $timestamp)

                    MERGE (e)-[r:HAS_FACT]->(f)
                    SET r.created_at = coalesce(r.created_at, $timestamp),
                        r.updated_at = $timestamp
                    """,
                    event_id=event_id,
                    fact_id=fact_id,
                    fact=fact,
                    timestamp=timestamp,
                )

            # Create extracted entities
            for entity in entities:
                name = entity.get("name")
                entity_type = entity.get("type", "Topic")

                if not name:
                    continue

                label = self.safe_label(entity_type)

                session.run(
                    f"""
                    MERGE (n:{label} {{name: $name}})
                    SET n.updated_at = $timestamp,
                        n.created_at = coalesce(n.created_at, $timestamp)
                    """,
                    name=name,
                    timestamp=timestamp,
                )

            # Create extracted relationships
            for rel in relationships:
                source = rel.get("source")
                relation = rel.get("relation", "RELATED_TO")
                target = rel.get("target")
                props = rel.get("properties", {})

                if not source or not target:
                    continue

                safe_relation = self.safe_relationship(relation)

                session.run(
                    f"""
                    MERGE (s:Entity {{name: $source}})
                    SET s.updated_at = $timestamp,
                        s.created_at = coalesce(s.created_at, $timestamp)

                    MERGE (t:Entity {{name: $target}})
                    SET t.updated_at = $timestamp,
                        t.created_at = coalesce(t.created_at, $timestamp)

                    MERGE (s)-[r:{safe_relation}]->(t)
                    SET r.updated_at = $timestamp,
                        r.created_at = coalesce(r.created_at, $timestamp),
                        r.properties = $properties
                    """,
                    source=source,
                    target=target,
                    timestamp=timestamp,
                    properties=json.dumps(props),
                )

        return event_id

    def get_recent_experiences(self, speaker: str, limit: int = 10):
        """
        Retrieves recent episodic memories for one person.
        """

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (p:Person {name: $speaker})-[:HAD_EXPERIENCE]->(e:Event)
                RETURN e.text AS text,
                       e.timestamp AS timestamp,
                       e.emotion AS emotion,
                       e.importance_score AS importance_score
                ORDER BY e.timestamp DESC
                LIMIT $limit
                """,
                speaker=speaker,
                limit=limit,
            )

            return [dict(record) for record in result]

    def search_experiences_by_keyword(
        self,
        speaker: str,
        keyword: str,
        limit: int = 10,
    ):
        """
        Basic keyword search in episodic memory.
        """

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (p:Person {name: $speaker})-[:HAD_EXPERIENCE]->(e:Event)
                WHERE toLower(e.text) CONTAINS toLower($keyword)
                RETURN e.text AS text,
                       e.timestamp AS timestamp,
                       e.emotion AS emotion,
                       e.importance_score AS importance_score
                ORDER BY e.timestamp DESC
                LIMIT $limit
                """,
                speaker=speaker,
                keyword=keyword,
                limit=limit,
            )

            return [dict(record) for record in result]

    def safe_label(self, label: str) -> str:
        """
        Prevent Cypher injection through labels.
        """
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

        return label if label in allowed else "Topic"

    def safe_relationship(self, relation: str) -> str:
        """
        Prevent Cypher injection through relationship names.
        """
        relation = relation.upper().strip()
        relation = "".join(
            char if char.isalnum() or char == "_" else "_"
            for char in relation
        )

        return relation or "RELATED_TO"