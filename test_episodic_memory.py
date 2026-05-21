from episodic_memory import EpisodicMemoryNeo4j


memory = EpisodicMemoryNeo4j()

event_id = memory.store_experience(
    speaker="Sarthak",
    text="I am building a laptop memory agent that stores conversations in a knowledge graph.",
    emotion_label="neutral",
    emotion_score=0.13,
    importance_score=0.7,
    extracted={
        "topics": [
            "laptop memory agent",
            "knowledge graph",
            "conversation memory",
        ],
        "facts": [
            "Sarthak is building a laptop memory agent.",
            "The laptop memory agent stores conversations in a knowledge graph.",
        ],
        "entities": [
            {"name": "Sarthak", "type": "Person"},
            {"name": "Laptop Memory Agent", "type": "Project"},
            {"name": "Knowledge Graph", "type": "Technology"},
        ],
        "relationships": [
            {
                "source": "Sarthak",
                "relation": "WORKING_ON",
                "target": "Laptop Memory Agent",
                "properties": {
                    "date": "timestamp_unknown",
                    "emotion": "neutral",
                },
            },
            {
                "source": "Laptop Memory Agent",
                "relation": "USES",
                "target": "Knowledge Graph",
                "properties": {
                    "date": "timestamp_unknown",
                    "emotion": "neutral",
                },
            },
        ],
    },
)

print("Stored event:", event_id)

recent = memory.get_recent_experiences("Sarthak")
print("Recent memories:")
for item in recent:
    print(item)

memory.close()