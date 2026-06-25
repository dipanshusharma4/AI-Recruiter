"""
archetype_definitions.py

Configuration file for Step 2.

Contains the archetypes and the indicators
used by the classifier.

No classification logic should be written here.
"""

ARCHETYPES = {

    "search_ml_engineer": {

        "title": [
            "search engineer",
            "ranking engineer",
            "relevance engineer",
            "machine learning engineer",
            "ml engineer",
            "retrieval engineer"
        ],

        "skills": [
            "embedding",
            "embeddings",
            "faiss",
            "milvus",
            "pinecone",
            "vector database",
            "semantic search",
            "retrieval",
            "ranking",
            "recommendation",
            "nlp",
            "rag"
        ],

        "career": [
            "retrieval",
            "ranking",
            "matching",
            "recommendation",
            "semantic search",
            "production ml"
        ]
    },


    "data_engineer": {

        "title": [
            "data engineer",
            "analytics engineer"
        ],

        "skills": [
            "spark",
            "airflow",
            "dbt",
            "kafka",
            "warehouse",
            "etl"
        ],

        "career": [
            "etl",
            "pipeline",
            "warehouse",
            "batch processing"
        ]
    },


    "generalist_ml": {

        "title": [
            "machine learning engineer",
            "ml engineer",
            "data scientist"
        ],

        "skills": [
            "tensorflow",
            "pytorch",
            "scikit",
            "classification",
            "regression"
        ],

        "career": [
            "model training",
            "experiments",
            "machine learning"
        ]
    },


    "ml_researcher": {

        "title": [
            "research scientist",
            "research engineer"
        ],

        "skills": [
            "paper",
            "publication",
            "benchmark"
        ],

        "career": [
            "research",
            "academic",
            "laboratory"
        ]
    },


    "cv_speech": {

        "title": [
            "computer vision engineer"
        ],

        "skills": [
            "opencv",
            "cnn",
            "yolo",
            "speech recognition",
            "tts"
        ],

        "career": [
            "image processing",
            "video",
            "audio"
        ]
    },


    "software_engineer": {

        "title": [
            "backend engineer",
            "frontend engineer",
            "full stack engineer",
            "software engineer"
        ],

        "skills": [
            "react",
            "node",
            "spring",
            "django",
            "java"
        ],

        "career": [
            "web application",
            "backend",
            "frontend"
        ]
    },


    "off_domain": {

        "title": [
            "marketing",
            "accountant",
            "civil engineer",
            "operations",
            "sales"
        ],

        "skills": [

        ],

        "career": [

        ]
    }

}
