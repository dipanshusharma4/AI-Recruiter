def parse_jd(jd_text):

    structured_jd = {
  "role_title": "Senior AI Engineer",

  "experience_range": {
    "min": 5,
    "max": 9
  },

  "target_archetype": "search_ml_engineer",

  "must_have": [
    "retrieval_systems",
    "ranking_systems",
    "vector_databases",
    "python",
    "evaluation_frameworks"
  ],

  "good_to_have": [
    "lora",
    "qlora",
    "peft",
    "learning_to_rank",
    "hr_tech",
    "distributed_systems",
    "open_source"
  ],

  "negative_signals": [
    "pure_research_only",
    "langchain_only_experience",
    "no_recent_production_coding",
    "consulting_only_career",
    "cv_only_background",
    "speech_only_background"
  ],

  "behavioral_preferences": [
    "open_to_work",
    "recruiter_engagement",
    "recent_activity"
  ],

  "behavioral_importance": {
    "open_to_work": True,
    "recent_activity": True,
    "recruiter_response_rate": True,
    "interview_completion_rate": True
  },

  "location_preferences": [
    "noida",
    "pune",
    "delhi_ncr",
    "hyderabad",
    "mumbai"
  ],

  "required_experience_signals": [
    "retrieval_systems",
    "ranking_systems",
    "recommendation_systems",
    "matching_systems",
    "production_ml"
  ],

  "preferred_notice_period_days": 30,

  "hidden_intent": "Production search, retrieval, ranking or matching engineer who can ship quickly in a startup environment."
}

    return structured_jd