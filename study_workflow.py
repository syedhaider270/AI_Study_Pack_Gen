
import os
import time
from groq import Groq


class StudyPackWorkflow:
    """
    Five-stage AI Study Pack Generator.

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

    # ==================================================
    # COMMON AI CALL
    # ==================================================

    def call_ai(
        self,
        system_prompt,
        user_prompt,
        stage_name,
        max_tokens=4000
    ):
        """Make Groq API calls with error handling."""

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
                    max_completion_tokens=max_tokens,
                    reasoning_effort="low",
                    include_reasoning=False
                )

                if not response.choices:
                    raise RuntimeError(
                        "Groq returned no completion choices."
                    )

                choice = response.choices[0]
                result = choice.message.content

                if not result or not result.strip():

                    finish_reason = choice.finish_reason

                    raise RuntimeError(
                        f"Empty AI response. "
                        f"Finish reason: {finish_reason}"
                    )

                return result.strip()

            except Exception as e:

                error = str(e).lower()
                status_code = getattr(e, "status_code", None)

                # Token limit errors should not be retried.
                if (
                    status_code == 413
                    or "tokens per minute" in error
                    or "request too large" in error
                    or "empty ai response" in error
                    or "no completion choices" in error
                ):
                    raise RuntimeError(
                        f"{stage_name}: {str(e)}"
                    ) from e

                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"{stage_name} failed after "
                        f"{max_retries} attempts: {str(e)}"
                    ) from e

                time.sleep(2 ** attempt)

    # ==================================================
    # VALIDATE RESPONSE
    # ==================================================

    def validate_response(self, result, stage_name):

        if not isinstance(result, str):
            raise ValueError(
                f"{stage_name}: Invalid AI response."
            )

        if len(result.strip()) < 30:
            raise ValueError(
                f"{stage_name}: AI response is incomplete."
            )

        return result.strip()

    # ==================================================
    # STAGE 1: PLANNING
    # ==================================================

    def planning_stage(self, user_data):

        system_prompt = """
        You are an expert educational curriculum planner.

        Create a personalized learning plan.

        Include:

        1. Learning goals
        2. Learning modules
        3. Topics and subtopics
        4. Estimated time for each module
        5. Recommended learning sequence
        6. Weekly study schedule
        7. Important concepts
        8. Expected learning outcomes

        Respect the student's available study hours.
        Do not invent syllabus requirements.
        Identify assumptions clearly.

        Return structured Markdown.
        """

        user_prompt = f"""
        STUDENT INFORMATION

        Subject: {user_data['subject']}
        Topic: {user_data['topic']}
        Level: {user_data['level']}
        Duration: {user_data['duration']}
        Weekly Study Hours: {user_data['hours']}

        Learning Objectives:
        {user_data['objectives']}

        Additional Syllabus:
        {user_data.get('syllabus', 'Not provided')}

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

    # ==================================================
    # STAGE 2: CONTENT GENERATION
    # ==================================================

    def content_generation_stage(self):

        system_prompt = """
        You are an expert educational content developer.

        Generate comprehensive, beginner-friendly study material.

        Include:

        1. Detailed study notes
        2. Definitions and fundamental concepts
        3. Step-by-step explanations
        4. Practical examples
        5. Important formulas
        6. Common mistakes
        7. Examination preparation points
        8. Flashcards with questions and answers

        Adapt explanations to the student's level.
        Follow the approved learning plan.
        Avoid unrelated topics.

        Use Markdown headings and tables.
        """

        user_prompt = f"""
        STUDENT PROFILE:
        {self.context['user_data']}

        APPROVED LEARNING PLAN:
        {self.context['learning_plan']}

        Generate the study material.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Content Generation Stage",
            max_tokens=6000
        )

        result = self.validate_response(
            result,
            "Content Generation Stage"
        )

        self.context["study_content"] = result
        self.stage_results["content"] = result

        return result

    # ==================================================
    # STAGE 3: ASSESSMENT
    # ==================================================

    def assessment_stage(self):

        system_prompt = """
        You are an educational assessment specialist.

        Create an assessment based strictly on the study content.

        Include:

        1. Multiple-choice questions
        2. Four options per MCQ
        3. Correct answers
        4. Answer explanations
        5. Short-answer questions
        6. Short-answer solutions
        7. Easy, Medium and Hard difficulty levels

        Test understanding, application and analytical ability.

        Do not introduce questions outside the supplied content.
        """

        user_prompt = f"""
        STUDENT LEVEL:
        {self.context['user_data']['level']}

        LEARNING OBJECTIVES:
        {self.context['user_data']['objectives']}

        STUDY CONTENT:
        {self.context['study_content']}

        Generate the assessment.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Assessment Stage",
            max_tokens=3500
        )

        result = self.validate_response(
            result,
            "Assessment Stage"
        )

        self.context["assessment"] = result
        self.stage_results["assessment"] = result

        return result

    # ==================================================
    # STAGE 4: REVIEW
    # ==================================================

    def review_stage(self):

        system_prompt = """
        You are a strict academic quality assurance reviewer.

        Review the study pack excerpts against the student's
        requirements and learning objectives.

        Evaluate:

        1. Learning objective coverage
        2. Explanation quality
        3. Completeness of notes
        4. Practical examples
        5. Formulas and definitions
        6. Assessment question quality
        7. Answer consistency
        8. Difficulty levels
        9. Study schedule
        10. Repetition and missing content

        Do not claim external factual verification.

        Return:

        - Overall quality: PASS or NEEDS IMPROVEMENT
        - Score out of 100
        - Strengths
        - Identified issues
        - Specific refinement instructions

        Be critical and concise.
        """

        profile = str(
            self.context.get("user_data", {})
        )[:1000]

        plan = str(
            self.context.get("learning_plan", "")
        )[:2000]

        content = str(
            self.context.get("study_content", "")
        )[:5000]

        assessment = str(
            self.context.get("assessment", "")
        )[:2500]

        user_prompt = f"""
        STUDENT REQUIREMENTS:
        {profile}

        LEARNING PLAN:
        {plan}

        STUDY CONTENT:
        {content}

        ASSESSMENT:
        {assessment}

        Review these excerpts and provide actionable
        refinement instructions.

        Do not assume omitted sections were reviewed.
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

    # ==================================================
    # STAGE 5: REFINEMENT
    # ==================================================

    def refinement_stage(self):

        system_prompt = """
        You are a senior educational content editor.

        Refine the study pack using the quality review.

        You must:

        1. Correct identified weaknesses.
        2. Improve unclear explanations.
        3. Address missing learning objectives.
        4. Improve assessment quality.
        5. Correct answer inconsistencies.
        6. Remove unnecessary repetition.
        7. Improve study schedule organization.
        8. Preserve useful original content.

        Produce a complete, polished study pack.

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

        Do not invent references or claim external verification.
        Use professional Markdown formatting.
        """

        # Limit the refinement context to prevent oversized requests.

        profile = str(
            self.context.get("user_data", {})
        )[:1200]

        plan = str(
            self.context.get("learning_plan", "")
        )[:3000]

        content = str(
            self.context.get("study_content", "")
        )[:7000]

        assessment = str(
            self.context.get("assessment", "")
        )[:3500]

        review = str(
            self.context.get("review", "")
        )[:2000]

        user_prompt = f"""
        STUDENT PROFILE:
        {profile}

        APPROVED LEARNING PLAN:
        {plan}

        ORIGINAL STUDY CONTENT:
        {content}

        ASSESSMENT:
        {assessment}

        QUALITY REVIEW:
        {review}

        Produce the complete refined study pack.

        Preserve important technical information.
        Correct the problems identified in the review.
        Do not claim to reproduce omitted material.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            "Refinement Stage",
            max_tokens=6000
        )

        result = self.validate_response(
            result,
            "Refinement Stage"
        )

        self.context["final_study_pack"] = result
        self.stage_results["refinement"] = result

        return result

    # ==================================================
    # COMPLETE WORKFLOW
    # ==================================================

    def generate_study_pack(
        self,
        user_data,
        progress_callback=None
    ):
        """
        Execute all five workflow stages sequentially.

        This method MUST remain inside the class.
        """

        # Reset context for a new study pack.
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


# ==================================================
# OPTIONAL LOCAL TEST
# ==================================================

if __name__ == "__main__":

    print("StudyPackWorkflow class loaded successfully.")

    print(
        "generate_study_pack available:",
        hasattr(StudyPackWorkflow, "generate_study_pack")
    )
