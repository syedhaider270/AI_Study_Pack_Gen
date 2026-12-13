
import os
import time
from groq import Groq


class StudyPackWorkflow:
    """
    Multi-stage AI workflow for personalized study-pack generation.

    Stages:
    1. Planning
    2. Content Generation
    3. Assessment
    4. Review
    5. Refinement
    """

    def __init__(self, api_key=None, model="openai/gpt-oss-20b"):

        self.api_key = api_key or os.getenv("GROQ_API_KEY")

        if not self.api_key:
            raise ValueError("Groq API key is missing.")

        self.client = Groq(api_key=self.api_key)
        self.model = model

        self.context = {}
        self.stage_results = {}

    # --------------------------------------------------
    # COMMON AI CALL FUNCTION
    # --------------------------------------------------

    def call_ai(
        self,
        system_prompt,
        user_prompt,
        stage_name,
        max_tokens=7500
    ):
        """Call Groq with retry and token-limit error handling."""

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
                    max_tokens=max_tokens
                )

                result = response.choices[0].message.content

                if not result or not result.strip():
                    raise ValueError(
                        "The AI returned an empty response."
                    )

                return result.strip()

            except Exception as e:

                error_message = str(e).lower()
                status_code = getattr(e, "status_code", None)

                # Do not retry oversized requests.
                if (
                    status_code == 413
                    or "tokens per minute" in error_message
                    or "request too large" in error_message
                ):

                    raise RuntimeError(
                        f"{stage_name}: Request exceeded Groq's "
                        "token limit. Reduce the prompt size "
                        "or output token limit."
                    ) from e

                # Retry other temporary errors.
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
        """Basic response validation."""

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

        Your plan must include:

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
        Clearly identify any assumptions.
        Return a well-structured Markdown document.
        """

        user_prompt = f"""
        STUDENT INFORMATION:

        Subject: {user_data['subject']}
        Topic: {user_data['topic']}
        Knowledge Level: {user_data['level']}
        Completion Duration: {user_data['duration']}
        Weekly Study Hours: {user_data['hours']}

        Learning Objectives:
        {user_data['objectives']}

        Additional Syllabus / Reference Material:
        {user_data['syllabus'] or 'Not provided'}

        Create the personalized learning plan.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Planning Stage",
            max_tokens=4000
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

        Generate comprehensive but easy-to-understand study material
        using the student's profile and approved learning plan.

        Include:

        1. Detailed study notes for every planned module
        2. Definitions and fundamental concepts
        3. Step-by-step explanations
        4. Practical examples and applications
        5. Important formulas, where applicable
        6. Common mistakes and misconceptions
        7. Key points for examination preparation
        8. Flashcards with questions and answers

        Adapt explanations to the student's knowledge level.

        Maintain consistency with the learning plan.
        Do not introduce unrelated topics.
        Use Markdown headings and tables where appropriate.
        """

        user_prompt = f"""
        STUDENT PROFILE:
        {self.context['user_data']}

        APPROVED LEARNING PLAN:
        {self.context['learning_plan']}

        Generate the complete study material.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Content Generation Stage",
            max_tokens=7500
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

        Create an assessment strictly based on the supplied study content.

        Include:

        1. Multiple-choice questions (MCQs)
        2. Four options per MCQ
        3. Correct answers
        4. Explanations for correct answers
        5. Short-answer questions
        6. Answers to short questions
        7. Difficulty levels: Easy, Medium and Hard

        Generate a balanced assessment that tests understanding,
        application and analytical ability.

        Do not create questions outside the supplied study content.
        Clearly label every correct answer.
        """

        user_prompt = f"""
        STUDENT LEVEL:
        {self.context['user_data']['level']}

        LEARNING OBJECTIVES:
        {self.context['user_data']['objectives']}

        STUDY CONTENT:
        {self.context['study_content']}

        Generate the assessment with answers and explanations.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Assessment Stage",
            max_tokens=4000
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

        Review the supplied study-pack material against the student's
        requirements and approved learning plan.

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

        Return a structured review containing:

        - Overall quality: PASS or NEEDS IMPROVEMENT
        - Score out of 100
        - Strengths
        - Identified issues
        - Specific refinement instructions

        Be critical. Do not automatically approve weak content.
        Keep the review concise and actionable.
        """

        # Keep review input within a controlled size.

        student_profile = str(
            self.context.get("user_data", {})
        )[:1500]

        learning_plan = str(
            self.context.get("learning_plan", "")
        )[:3000]

        study_content = str(
            self.context.get("study_content", "")
        )[:8000]

        assessment = str(
            self.context.get("assessment", "")
        )[:4000]

        user_prompt = f"""
        ORIGINAL STUDENT REQUIREMENTS:
        {student_profile}

        LEARNING PLAN:
        {learning_plan}

        STUDY NOTES:
        {study_content}

        ASSESSMENT:
        {assessment}

        Review the supplied material and provide
        specific refinement instructions.

        IMPORTANT:
        The supplied material may be abbreviated.
        Identify limitations caused by missing content.
        Do not assume that omitted sections have been reviewed.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Review Stage",
            max_tokens=1200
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

        Your job is to refine the entire study pack using the
        quality review provided.

        You must:

        1. Correct identified weaknesses.
        2. Improve unclear explanations.
        3. Address missing learning objectives.
        4. Improve assessment quality.
        5. Correct inconsistencies between answers and questions.
        6. Remove unnecessary repetition.
        7. Improve study schedule organization.
        8. Preserve useful original content.

        Produce ONE complete, polished and final study pack.

        Final output must contain:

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

        If a section is not applicable, clearly state that.
        Do not invent factual references or claim external verification.
        Use professional, readable Markdown formatting.
        """

        user_prompt = f"""
        STUDENT PROFILE:
        {self.context['user_data']}

        APPROVED LEARNING PLAN:
        {self.context['learning_plan']}

        ORIGINAL STUDY CONTENT:
        {self.context['study_content']}

        ASSESSMENT:
        {self.context['assessment']}

        QUALITY REVIEW:
        {self.context['review']}

        Apply the review recommendations and generate
        the complete refined study pack.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Refinement Stage",
            max_tokens=7500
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

    def generate_study_pack(self, user_data, progress_callback=None):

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
