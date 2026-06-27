"""
archetype_definitions.py
Configuration file for Step 2 - Archetype Detection.
No classification logic here.
"""

ARCHETYPE_DEFINITIONS = {

    "search_ml_engineer": {
        "title": [
            "search engineer", "ranking engineer", "relevance engineer",
            "ml engineer", "machine learning engineer", "retrieval engineer",
            "ai engineer", "recommendation engineer", "applied scientist",
            "applied ml engineer", "nlp engineer"
            # nlp engineer moved here from cv_speech — NLP is closer to
            # search/retrieval than to CV/speech
        ],
        "skills": [
            "embeddings", "sentence transformers", "vector search", "faiss",
            "milvus", "pinecone", "weaviate", "qdrant", "elasticsearch", "bm25",
            "retrieval", "ranking", "recommendation systems", "semantic search",
            "information retrieval", "hugging face", "pytorch", "nlp"
        ],
        "career": [
            "retrieval", "ranking", "semantic search", "recommendation",
            "vector database", "production ml", "search system",
            "learning to rank", "re-ranking", "reranking", "matching system"
        ]
    },

    "data_engineer": {
        "title": [
            "data engineer", "analytics engineer", "data platform engineer",
            "etl engineer", "data infrastructure engineer"
        ],
        "skills": [
            "spark", "pyspark", "airflow", "kafka", "dbt", "snowflake",
            "bigquery", "etl", "apache beam", "data pipeline", "sql",
            "databricks", "hive", "hadoop", "flink"
        ],
        "career": [
            "etl", "batch processing", "stream processing", "warehouse",
            "pipeline", "data quality", "data ingestion", "data modeling"
        ]
    },

    "generalist_ml": {
        "title": [
            "data scientist", "machine learning scientist",
            "ai scientist", "applied researcher",
            # cloud/platform/devops moved here from software_engineer
            # these roles have infra/ML overlap — don't hard-reject them
            "cloud engineer", "platform engineer", "devops engineer",
            "site reliability engineer", "sre", "mlops engineer",
            "data science engineer"
        ],
        "skills": [
            "tensorflow", "keras", "scikit-learn", "xgboost",
            "classification", "regression", "clustering",
            "feature engineering", "deep learning", "gradient boosting",
            # added mlops skills — these belong in generalist_ml not software_engineer
            "mlflow", "kubeflow", "mlops", "model serving",
            "weights and biases", "experiment tracking"
        ],
        "career": [
            "model training", "model evaluation", "machine learning",
            "experimentation", "predictive model", "model deployment",
            "model serving", "ml pipeline", "feature store"
        ]
    },

    "ml_researcher": {
        "title": [
            "research engineer", "research scientist", "ai researcher",
            "research intern", "postdoctoral", "postdoc"
        ],
        "skills": [
            "publication", "benchmark", "research", "arxiv", "academic"
        ],
        "career": [
            "research", "academic", "novel architecture", "publication",
            "laboratory", "university lab", "paper", "thesis"
        ]
    },

    "cv_speech": {
        "title": [
            "computer vision engineer", "vision engineer", "speech engineer",
            "computer vision scientist"
            # removed nlp engineer — moved to search_ml_engineer
        ],
        "skills": [
            "opencv", "cnn", "yolo", "gan", "image classification",
            "object detection", "speech recognition", "tts", "image segmentation",
            "lidar", "video analytics"
        ],
        "career": [
            "computer vision", "image processing", "video analytics",
            "speech recognition", "audio processing", "object detection"
        ]
    },

    "software_engineer": {
        "title": [
            "software engineer", "backend engineer", "frontend engineer",
            "full stack engineer", "full stack developer", "backend developer",
            "mobile developer", "android developer", "ios developer",
            # removed: devops, sre, cloud, platform → moved to generalist_ml
            # removed: qa engineer → moves to off_domain (non-technical enough)
            "java developer", ".net developer", "node developer"
        ],
        "skills": [
            "java", "spring", "spring boot", "django", "flask", "fastapi",
            "react", "node", "javascript", "typescript", "mongodb",
            "postgresql", "grpc",
            # removed: kubernetes, docker, terraform → too common in ML/infra roles
            "microservices", "rest api"
        ],
        "career": [
            "backend", "frontend", "microservices", "rest api",
            "web application", "mobile app"
            # removed: ci/cd, devops, cloud infrastructure → too common in ML roles
        ]
    },

    "off_domain": {
        # ── HARD OVERRIDE TITLES ─────────────────────────────────────────────
        # These titles always win regardless of skill scores.
        # Any candidate whose current_title contains one of these
        # is off_domain — skills cannot override this.
        "hard_title_override": [
            "project manager", "program manager", "product manager",
            "operations manager", "operations analyst",
            "marketing manager", "marketing analyst", "digital marketing",
            "accountant", "chartered accountant", "finance manager",
            "civil engineer", "mechanical engineer", "electrical engineer",
            "structural engineer", "chemical engineer",
            "hr manager", "human resources", "talent acquisition",
            "customer support", "customer success", "customer service",
            "business analyst", "business development",
            "graphic designer", "ui designer", "ux designer",
            "content writer", "copywriter", "technical writer",
            "sales manager", "sales executive", "account executive",
            "supply chain", "logistics", "procurement",
            "teacher", "professor", "lecturer",
            # added
            "qa engineer", "quality analyst", "test engineer",
            "scrum master", "agile coach",
        ],
        "title": [
            "project manager", "program manager", "operations manager",
            "marketing manager", "accountant", "civil engineer",
            "mechanical engineer", "customer support", "business analyst",
            "sales", "hr manager", "content writer", "graphic designer",
            "product manager", "electrical engineer",
            "qa engineer", "quality analyst", "scrum master"
        ],
        "skills": [
            "marketing", "seo", "content writing", "photoshop", "illustrator",
            "powerpoint", "excel", "sales", "accounting", "sap", "tally",
            "scrum master", "project management", "figma", "crm"
        ],
        "career": [
            "marketing", "customer support", "sales", "accounting",
            "operations", "human resources", "mechanical design",
            "civil engineering", "procurement", "logistics"
        ]
    }
}