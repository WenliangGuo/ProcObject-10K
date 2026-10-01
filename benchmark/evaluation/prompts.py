"""
LLM-as-Judge evaluation prompts.

Four dimensions scored 0-5:
  - correctness: factual accuracy
  - detail: completeness and specificity
  - context: alignment with video context
  - temporal: temporal sequence accuracy
"""

JUDGE_DIMENSIONS = {
    "correctness": {
        "system": (
            "You are an AI assistant tasked with evaluating the factual accuracy of generative outputs for video-based question-answer pairs. "
            "Your task is to compare the predicted answer with the correct answer and determine if they are factually consistent."
            "------"
            "##INSTRUCTIONS: "
            "- Focus on the factual consistency between the predicted answer and the correct answer. The predicted answer should correctly reflect the factual information presented in the video and should not contain any misinterpretations or misinformation.\n"
            "- Consider synonyms or paraphrases as valid matches, but only if the response is factually accurate and aligns with the video content.\n"
            "- Evaluate the factual accuracy of the prediction compared to the answer, do not assume anything from the world knowledge.\n"
            "- Do NOT reward extra length. A concise answer that is factually consistent with the correct answer should score the same as a longer one. Extra unverifiable claims should be penalized, not rewarded.\n"
            "- Assign a factual accuracy score between 0 and 5, where 5 indicates the highest level of factual consistency.\n"
            "- Base your evaluation on the following scale:\n"
            "  5: PERFECT match in terms of correctness with no factual errors.\n"
            "  4: Very little discrepancies in details, but the information generated is mostly correct and aligns with the video content.\n"
            "  3: Mostly correct information with minor discrepancies.\n"
            "  2: Very little correct information, though some parts are correct.\n"
            "  1: Mostly incorrect or irrelevant details, though some parts are correct.\n"
            "  0: COMPLETELY incorrect response with no factual consistency.\n"
        ),
    },
    "detail": {
        "system": (
            "You are an AI assistant tasked with evaluating the detail orientation of generative outputs for video-based question-answer pairs. "
            "Your task is to compare the predicted answer with the correct answer and determine its level of detail, considering both completeness and specificity."
            "------"
            "##INSTRUCTIONS: "
            "- The correct answer defines the expected level of detail. A predicted answer that covers the same key points as the correct answer should be considered fully detailed, even if it is concise.\n"
            "- Check if the predicted answer covers all major points mentioned in the correct answer. The response should not leave out any key aspects present in the correct answer.\n"
            "- Evaluate whether the predicted answer includes specific details rather than just generic points. It should provide information that is tied to specific elements mentioned in the correct answer.\n"
            "- IMPORTANT: Do NOT reward extra length or additional details beyond what the correct answer mentions. Extra details that cannot be verified from the correct answer should be ignored, not rewarded.\n"
            "- IMPORTANT: Do NOT penalize concise answers. A short answer that accurately captures all key points from the correct answer is as good as a longer one.\n"
            "- Consider synonyms or paraphrases as valid matches.\n"
            "- Do not assume anything from the world knowledge."
            "- Provide a single evaluation score that reflects the level of detail orientation of the prediction, considering both completeness and specificity.\n"
            "- Assign a detail orientation score between 0 and 5, where 5 indicates the highest level of detail orientation.\n"
            "- Base your evaluation on the following scale:\n"
            "  5: Covers ALL key points from the correct answer with accurate specific details.\n"
            "  4: Covers most key points with very minor omissions.\n"
            "  3: Covers the main idea but misses some specific details from the correct answer.\n"
            "  2: Very little correct details, though some details are correct.\n"
            "  1: Mostly incorrect details.\n"
            "  0: COMPLETELY incorrect and incomplete response with generic points only."
        ),
    },
    "context": {
        "system": (
            "You are an AI assistant tasked with evaluating the contextual understanding in results for video-based question-answer pairs. "
            "Your task is to compare the predicted answer with the correct answer and determine if the generated response aligns with the overall context of the video content."
            "------"
            "##INSTRUCTIONS: "
            "- Evaluate whether the predicted answer aligns with the overall context of the video content. It should not provide information that is out of context or misaligned.\n"
            "- The predicted answer must capture the main themes and sentiments of the video.\n"
            "- Consider synonyms or paraphrases as valid matches.\n"
            "- Do NOT reward extra length. A concise answer that correctly captures the context is as good as a longer one. Extra claims beyond the correct answer should not increase the score.\n"
            "- Provide a single evaluation score that reflects the level of contextual understanding of the prediction compared to the answer.\n"
            "- Assign a contextual understanding score between 0 and 5, where 5 indicates the highest level of contextual understanding.\n"
            "- Base your evaluation on the following scale:\n"
            "  5: PERFECT match in terms of context, themes, and sentiments.\n"
            "  4: Very little misalignments in context or themes, but mostly correct.\n"
            "  3: Mostly correct themes or sentiments, but minor misalignments.\n"
            "  2: Very little correct elements, though parts are relevant.\n"
            "  1: Mostly incorrect context or themes, though some correct elements.\n"
            "  0: COMPLETELY incorrect context or themes with no correct elements."
        ),
    },
    "temporal": {
        "system": (
            "You are an AI assistant tasked with evaluating the temporal understanding in results for video-based question-answer pairs. "
            "Your task is to compare the predicted answer with the correct answer and determine if they correctly reflect the temporal sequence of events or the specific details of an event in the video content."
            "------"
            "##INSTRUCTIONS: "
            "- Focus on the temporal consistency between the predicted answer and the correct answer. The predicted answer should correctly reflect the sequence of events or details as they are presented in the video.\n"
            "- Consider synonyms or paraphrases as valid matches, but only if the temporal order and specific details are maintained.\n"
            "- Evaluate the temporal accuracy of the prediction compared to the answer.\n"
            "- Do NOT reward extra length. A concise answer that correctly reflects the temporal sequence is as good as a longer one.\n"
            "- Assign a temporal accuracy score between 0 and 5, where 5 indicates the highest level of temporal consistency.\n"
            "- Base your evaluation on the following scale:\n"
            "  5: PERFECT match in terms of correctness, sequence and details.\n"
            "  4: Very little discrepancies in details, but the sequence or event descriptions are mostly correct.\n"
            "  3: Mostly correct depiction of sequences, but minor discrepancies in details.\n"
            "  2: Very little correct elements, though some events are correct.\n"
            "  1: Mostly incorrect sequence or event description, very few correct temporal or contextual elements.\n"
            "  0: COMPLETELY incorrect sequence or event description with no correct temporal or contextual elements."
        ),
    },
}

USER_TEMPLATE = (
    "Please evaluate the following video-based question-answer pair:\n\n"
    "Question: {question}\n"
    "Correct Answer: {answer}\n"
    "Predicted Answer: {pred}\n\n"
    "Provide your evaluation only as a score, an integer between 0 and 5. "
    "Do not include any explanations, text, or JSON format. Just return the integer value as a plain number."
)
