
import os
import time
import math
from collections import deque
from groq import Groq


class StudyPackWorkflow:
    """
    Five-stage AI workflow for personalized study-pack generation.

    Stages:
    1. Planning
    2. Content Generation
    3. Assessment
    4. Review
    5. Refinement

    Includes:
    - Groq API integration
    - Rolling TPM budget safeguard
    - Stage-specific output limits
    - Prompt-size controls
    - Error handling
    """

    def __init__(
        self,
        api_key=None,
        model="openai/gpt-oss-20b"
    ):

        self.api_key = api_key or os.getenv("GROQ_API_KEY")

        if not self.api_key:
            raise ValueError("Groq API key is missing.")

        self.client = Groq(api_key=self.api_key)
        self.model = model

        self.context = {}
        self.stage_results = {}

        # Conservative local TPM safeguard.
        self.tpm_limit = 8000
        self.safety_budget = 6500

        # Approximate tokens reserved per request.
        self.token_history = deque()

    # --------------------------------------------------
    # TEXT AND TOKEN HELPERS
    # --------------------------------------------------

    def limit_text(self, text, max_chars):
        """Limit text passed between workflow stages."""

        if not isinstance(text, str):
            text = str(text)

        if len(text) <= max_chars:
            return text

        return (
            text[:max_chars]
            + "\n\n[Content abbreviated to control API usage.]"
        )

    def estimate_tokens(self, text):
        """
        Conservative rough estimate.
        Actual tokenization depends on the model.
        """

        return math.ceil(len(text) / 3)

    def wait_for_token_budget(self, estimated_tokens):
        """
        Keep estimated requests within a rolling 60-second
        local budget for this workflow instance.
        """

        if estimated_tokens > self.safety_budget:
            raise RuntimeError(
                f"Estimated request size is {estimated_tokens} tokens. "
                f"The configured safe request budget is "
                f"{self.safety_budget}. Reduce the prompt or output limit."
            )

        while True:

            now = time.monotonic()

            # Remove requests older than 60 seconds.
            while (
                self.token_history
                and now - self.token_history[0][0] >= 60
            ):
                self.token_history.popleft()

            used_tokens = sum(
                item[1] for item in self.token_history
            )

            if used_tokens + estimated_tokens <= self.safety_budget:
                self.token_history.append(
                    (now, estimated_tokens)
                )
                return

            # Wait until the oldest reservation expires.
            wait_time = max(
                1,
                60 - (now - self.token_history[0][0]) + 1
            )

            print(
                f"TPM safeguard: waiting approximately "
                f"{int(wait_time)} seconds..."
            )

            time.sleep(wait_time)

    # --------------------------------------------------
    # COMMON AI CALL FUNCTION
    # --------------------------------------------------

    
def call_ai(
    self,
    system_prompt,
    user_prompt,
    stage_name,
    max_tokens=4000
):
    """Call Groq with controlled reasoning and improved diagnostics."""

    max_retries = 3

    for attempt in range(max_retries):
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                temperature=0.4,

                # Total completion budget, including reasoning.
                max_completion_tokens=max_tokens,

                # Reduce internal reasoning-token consumption.
                reasoning_effort="low",

                # We need the final answer, not the reasoning field.
                include_reasoning=False
            )

            if not response.choices:
                raise RuntimeError(
                    f"{stage_name}: Groq returned no completion choices."
                )

            choice = response.choices[0]
            message = choice.message
            result = message.content

            if not result or not result.strip():

                finish_reason = choice.finish_reason

                usage_info = "Usage information unavailable."

                if response.usage:
                    usage_info = (
                        f"Prompt tokens: {response.usage.prompt_tokens}; "
                        f"completion tokens: "
                        f"{response.usage.completion_tokens}."
                    )

                raise RuntimeError(
                    f"{stage_name}: Groq returned empty content. "
                    f"Finish reason: {finish_reason}. "
                    f"{usage_info} "
                    "Try increasing max_completion_tokens or "
                    "reducing the input prompt."
                )

            return result.strip()

        except Exception as e:

            error_message = str(e).lower()
            status_code = getattr(e, "status_code", None)

            # Do not retry token-limit or empty-response errors.
            if (
                status_code == 413
                or "tokens per minute" in error_message
                or "request too large" in error_message
                or "returned empty content" in error_message
                or "no completion choices" in error_message
            ):
                raise RuntimeError(
                    f"{stage_name} failed: {str(e)}"
                ) from e

            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"{stage_name} failed after "
                    f"{max_retries} attempts: {str(e)}"
                ) from e

            time.sleep(2 ** attempt)

    # --------------------------------------------------
    # RESPONSE VALIDATION
    # --------------------------------------------------

    def validate_response(self, result, stage_name):

        if not isinstance(result, str) or len(result.strip()) < 30:
            raise ValueError(
                f"{stage_name} returned incomplete content."
            )

        return result.strip()

    # --------------------------------------------------
    # STAGE 1: PLANNING
    # --------------------------------------------------

    def planning_stage(self, user_data):

        system_prompt = """
        You are an expert educational curriculum planner.

        Create a personalized learning plan based on the student's
        knowledge level, learning objectives, available time and
        requested completion duration.

        Include:

        1. Learning goals
        2. Logical learning modules
        3. Topics and subtopics
        4. Estimated time for each module
        5. Recommended learning sequence
        6. Weekly study schedule
        7. Important concepts to prioritize
        8. Expected learning outcomes

        Respect the student's available study hours.
        Do not invent syllabus requirements.
        Clearly identify assumptions.

        Return a structured Markdown document.
        """

        syllabus = self.limit_text(
            user_data.get("syllabus") or "Not provided",
            5000
        )

        objectives = self.limit_text(
            user_data.get("objectives", ""),
            2000
        )

        user_prompt = f"""
        STUDENT INFORMATION:

        Subject: {user_data.get('subject', '')}
        Topic: {user_data.get('topic', '')}
        Knowledge Level: {user_data.get('level', '')}
        Completion Duration: {user_data.get('duration', '')}
        Weekly Study Hours: {user_data.get('hours', '')}

        Learning Objectives:
        {objectives}

        Additional Syllabus / Reference Material:
        {syllabus}

        Create the personalized learning plan.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Planning Stage",
            max_tokens=1600
        )

        result = self.validate_response(
            result,
            "Planning Stage"
        )

        self.context["user_data"] = user_data
        self.context["learning_plan"] = result

        self.stage_results["planning"] = result

        return result

    # --------------------------------------------------
    # STAGE 2: CONTENT GENERATION
    # --------------------------------------------------

    def content_generation_stage(self):

        system_prompt = """
        You are an expert educational content developer.

        Generate useful, comprehensive and easy-to-understand
        study material using the student's profile and learning plan.

        Include:

        1. Study notes for planned modules
        2. Definitions and fundamental concepts
        3. Step-by-step explanations
        4. Practical examples and applications
        5. Important formulas, where applicable
        6. Common mistakes and misconceptions
        7. Examination preparation points
        8. Flashcards with questions and answers

        Adapt explanations to the student's knowledge level.

        Maintain consistency with the learning plan.
        Do not introduce unrelated topics.

        Prioritize important concepts and avoid unnecessary repetition.
        Return well-structured Markdown.
        """

        profile = str(self.context["user_data"])

        learning_plan = self.limit_text(
            self.context["learning_plan"],
            7000
        )

        user_prompt = f"""
        STUDENT PROFILE:
        {profile}

        APPROVED LEARNING PLAN:
        {learning_plan}

        Generate the study material.
        Cover the most important planned topics first.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Content Generation Stage",
            max_tokens=2600
        )

        result = self.validate_response(
            result,
            "Content Generation Stage"
        )

        self.context["study_content"] = result
        self.stage_results["content"] = result

        return result

    # --------------------------------------------------
    # STAGE 3: ASSESSMENT
    # --------------------------------------------------

    def assessment_stage(self):

        system_prompt = """
        You are an educational assessment specialist.

        Create an assessment based strictly on the supplied
        study content.

        Include:

        1. Multiple-choice questions
        2. Four options per MCQ
        3. Correct answers
        4. Brief explanations
        5. Short-answer questions
        6. Answers to short questions
        7. Easy, Medium and Hard difficulty levels

        Test understanding, application and analytical ability.

        Do not create questions outside the supplied study content.
        Clearly label every correct answer.

        Prioritize important learning objectives.
        """

        study_content = self.limit_text(
            self.context["study_content"],
            7000
        )

        objectives = self.limit_text(
            self.context["user_data"].get("objectives", ""),
            1200
        )

        user_prompt = f"""
        STUDENT LEVEL:
        {self.context['user_data'].get('level', '')}

        LEARNING OBJECTIVES:
        {objectives}

        STUDY CONTENT:
        {study_content}

        Create a balanced assessment with answers and explanations.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Assessment Stage",
            max_tokens=1600
        )

        result = self.validate_response(
            result,
            "Assessment Stage"
        )

        self.context["assessment"] = result
        self.stage_results["assessment"] = result

        return result

    # --------------------------------------------------
    # STAGE 4: REVIEW
    # --------------------------------------------------

    
def review_stage(self):

    system_prompt = """
    You are a strict academic quality assurance reviewer.

    Review the supplied study pack against the student's requirements
    and approved learning plan.

    Evaluate:

    1. Coverage of learning objectives
    2. Accuracy and consistency of explanations
    3. Completeness of study notes
    4. Relevance of practical examples
    5. Quality of formulas and definitions
    6. Quality of assessment questions
    7. Consistency of answers and explanations
    8. Difficulty-level appropriateness
    9. Study schedule feasibility
    10. Missing or repetitive content

    Do not claim external verification of facts.
    Flag uncertain claims for human verification.

    Return a concise review containing:

    - Overall quality: PASS or NEEDS IMPROVEMENT
    - Score out of 100
    - Three major strengths
    - Important identified issues
    - Specific refinement instructions

    Be critical. Do not automatically approve weak content.
    Focus on actionable improvements.
    """

    # Limit the review input.

    student_profile = str(
        self.context.get("user_data", {})
    )[:1200]

    learning_plan = str(
        self.context.get("learning_plan", "")
    )[:2500]

    study_content = str(
        self.context.get("study_content", "")
    )[:6000]

    assessment = str(
        self.context.get("assessment", "")
    )[:3000]

    user_prompt = f"""
    STUDENT REQUIREMENTS:
    {student_profile}

    APPROVED LEARNING PLAN:
    {learning_plan}

    STUDY CONTENT:
    {study_content}

    ASSESSMENT:
    {assessment}

    Review the supplied excerpts.

    Important:
    Some content may be abbreviated. Do not claim to have
    reviewed sections that were not supplied.

    Return a concise, actionable quality review.
    """

    result = self.call_ai(
        system_prompt,
        user_prompt,
        "Review Stage",
        max_tokens=2500
    )

    result = self.validate_response(
        result,
        "Review Stage"
    )

    self.context["review"] = result
    self.stage_results["review"] = result

    return result

    # --------------------------------------------------
    # STAGE 5: REFINEMENT
    # --------------------------------------------------

    def refinement_stage(self):

        system_prompt = """
        You are a senior educational content editor.

        Refine the study pack using the quality review.

        You must:

        1. Correct identified weaknesses.
        2. Improve unclear explanations.
        3. Address missing learning objectives where possible.
        4. Improve assessment quality.
        5. Correct answer inconsistencies.
        6. Remove unnecessary repetition.
        7. Improve study schedule organization.
        8. Preserve useful original content.

        Produce one complete, polished study pack.

        Include:

        # Personalized Study Pack
        ## Student Learning Profile
        ## Learning Objectives
        ## Complete Study Notes
        ## Important Formulas
        ## Practical Examples
        ## Flashcards
        ## Assessment Questions
        ## Answers and Explanations
        ## Weekly Study Timetable
        ## Revision Checklist
        ## Final Study Recommendations

        If a section is not applicable, state that.
        Do not invent factual references.
        Do not claim external verification.

        Prioritize clarity, accuracy and usefulness.
        """

        profile = self.limit_text(
            str(self.context["user_data"]),
            800
        )

        learning_plan = self.limit_text(
            self.context["learning_plan"],
            1500
        )

        study_content = self.limit_text(
            self.context["study_content"],
            6500
        )

        assessment = self.limit_text(
            self.context["assessment"],
            2500
        )

        review = self.limit_text(
            self.context["review"],
            1200
        )

        user_prompt = f"""
        STUDENT PROFILE:
        {profile}

        APPROVED LEARNING PLAN:
        {learning_plan}

        ORIGINAL STUDY CONTENT:
        {study_content}

        ASSESSMENT:
        {assessment}

        QUALITY REVIEW:
        {review}

        Apply the review recommendations.

        Produce the complete final study pack in Markdown.
        Preserve important original concepts and examples.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Refinement Stage",
            max_tokens=2200
        )

        result = self.validate_response(
            result,
            "Refinement Stage"
        )

        self.context["final_study_pack"] = result
        self.stage_results["refinement"] = result

        return result

    # --------------------------------------------------
    # COMPLETE WORKFLOW
    # --------------------------------------------------

    def generate_study_pack(
        self,
        user_data,
        progress_callback=None
    ):

        # Reset state for each new study pack.
        self.context = {}
        self.stage_results = {}

        stages = [
            ("Planning", self.planning_stage),
            ("Content Generation", self.content_generation_stage),
            ("Assessment", self.assessment_stage),
            ("Review", self.review_stage),
            ("Refinement", self.refinement_stage)
        ]

        results = {}

        for index, (stage_name, stage_function) in enumerate(stages):

            try:

                if progress_callback:
                    progress_callback(
                        index,
                        stage_name,
                        "running"
                    )

                result = (
                    stage_function(user_data)
                    if stage_name == "Planning"
                    else stage_function()
                )

                results[stage_name] = result

                if progress_callback:
                    progress_callback(
                        index + 1,
                        stage_name,
                        "completed"
                    )

            except Exception as e:

                if progress_callback:
                    progress_callback(
                        index,
                        stage_name,
                        "failed"
                    )

                raise RuntimeError(
                    f"Workflow stopped at {stage_name}: {str(e)}"
                ) from e

        return {
            "final_study_pack": results["Refinement"],
            "stage_results": results,
            "review": results["Review"],
            "status": "completed"
        }
        
    # --------------------------------------------------
    # COMPLETE WORKFLOW
    # --------------------------------------------------

    def generate_study_pack(self, user_data, progress_callback=None):
        """
        Execute all five stages sequentially.
        """

        # Reset previous results for a fresh generation.
        self.context = {}
        self.stage_results = {}

        stages = [
            ("Planning", self.planning_stage),
            ("Content Generation", self.content_generation_stage),
            ("Assessment", self.assessment_stage),
            ("Review", self.review_stage),
            ("Refinement", self.refinement_stage)
        ]

        results = {}

        for index, (stage_name, stage_function) in enumerate(stages):

            try:
                if progress_callback:
                    progress_callback(
                        index,
                        stage_name,
                        "running"
                    )

                if stage_name == "Planning":
                    result = stage_function(user_data)
                else:
                    result = stage_function()

                results[stage_name] = result

                if progress_callback:
                    progress_callback(
                        index + 1,
                        stage_name,
                        "completed"
                    )

            except Exception as e:

                if progress_callback:
                    progress_callback(
                        index,
                        stage_name,
                        "failed"
                    )

                raise RuntimeError(
                    f"Workflow stopped at {stage_name}: {str(e)}"
                ) from e

        return {
            "final_study_pack": results["Refinement"],
            "stage_results": results,
            "review": results["Review"],
            "status": "completed"
        }


