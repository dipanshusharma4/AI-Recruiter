"""
Semantic Role Profiles

These profiles are embedded using Sentence Transformers.
Each candidate embedding is compared against these profiles
to determine the closest professional archetype.

This file should NEVER contain classification logic.
It only stores semantic knowledge about different engineering roles.
"""

ROLE_PROFILES = {

    "search_ml_engineer": """
    Engineers who build search, retrieval and ranking systems.
    Experience designing semantic search, vector databases,
    embeddings, recommendation engines, retrieval augmented generation,
    information retrieval, matching systems, BM25, FAISS, Milvus,
    Elasticsearch, ranking pipelines, production machine learning,
    relevance optimization, retrieval evaluation, recommendation quality,
    ANN search, vector indexing and scalable search infrastructure.
    """,

    "ai_engineer": """
    Engineers building production AI systems using Large Language Models,
    NLP, embeddings, transformers, prompt engineering,
    retrieval augmented generation, vector databases,
    inference pipelines, fine tuning, model deployment,
    evaluation frameworks, AI APIs and scalable AI products.
    """,

    "ml_engineer": """
    Machine Learning engineers responsible for model training,
    feature engineering, experimentation,
    model deployment, MLOps, inference,
    supervised learning, deep learning,
    TensorFlow, PyTorch, Kubeflow,
    ML pipelines and production machine learning systems.
    """,

    "data_engineer": """
    Engineers responsible for building scalable data platforms,
    ETL pipelines, Spark, Airflow,
    Kafka, Apache Beam,
    Snowflake, BigQuery,
    warehouses, streaming pipelines,
    data quality,
    distributed data processing,
    analytics infrastructure and backend data systems.
    """,

    "data_scientist": """
    Professionals performing statistical analysis,
    experimentation,
    predictive modeling,
    machine learning,
    hypothesis testing,
    feature engineering,
    dashboards,
    business analytics,
    classification,
    regression,
    clustering,
    forecasting,
    model evaluation and data visualization.
    """,

    "backend_engineer": """
    Engineers developing backend services,
    REST APIs,
    microservices,
    distributed systems,
    Java,
    Spring Boot,
    Django,
    Flask,
    FastAPI,
    PostgreSQL,
    Redis,
    authentication,
    scalability,
    server-side development
    and production software engineering.
    """,

    "mlops_engineer": """
    Engineers deploying and monitoring machine learning systems.
    Experience with Docker,
    Kubernetes,
    Kubeflow,
    CI/CD,
    model serving,
    experiment tracking,
    ML infrastructure,
    cloud deployment,
    monitoring,
    versioning,
    production AI infrastructure.
    """,

    "research_engineer": """
    Engineers working on cutting-edge AI research,
    publications,
    novel architectures,
    experimentation,
    transformer research,
    computer vision,
    NLP research,
    academic projects,
    benchmarking,
    scientific development and innovation.
    """,

    "fullstack_engineer": """
    Engineers building complete web applications.
    React,
    Angular,
    Vue,
    Node.js,
    backend APIs,
    frontend development,
    databases,
    authentication,
    deployment,
    cloud services and full software delivery.
    """,

    "software_engineer": """
    General software engineers building production systems,
    backend services,
    frontend applications,
    APIs,
    cloud infrastructure,
    databases,
    scalable software,
    software architecture,
    engineering best practices
    and system design.
    """,

    "manager": """
    Engineering managers,
    technical leads,
    product managers,
    delivery managers,
    team leads responsible for planning,
    execution,
    mentoring,
    stakeholder communication,
    delivery management,
    hiring,
    roadmap planning,
    people leadership
    and organizational growth.
    """,

    "off_domain": """
    Professionals primarily working in
    HR,
    finance,
    accounting,
    sales,
    customer support,
    operations,
    marketing,
    civil engineering,
    mechanical engineering,
    manufacturing,
    healthcare,
    education,
    legal,
    administration
    or other non-software domains.
    """
}