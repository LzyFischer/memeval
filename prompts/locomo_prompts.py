# Prompts copied verbatim from snap-research/locomo @ 3eb6f2c (task_eval/gpt_utils.py). CC BY-NC 4.0.

QA_PROMPT = '\nBased on the above context, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.\n\nQuestion: {} Short answer:\n'

QA_PROMPT_CAT_5 = '\nBased on the above context, answer the following question.\n\nQuestion: {} Short answer:\n'

CONV_START_PROMPT = "Below is a conversation between two people: {} and {}. The conversation takes place over multiple days and the date of each conversation is wriiten at the beginning of the conversation.\n\n"

# task_eval/gpt_utils.py get_gpt_answers(): suffix appended to category-2 questions
CAT2_SUFFIX = ' Use DATE of CONVERSATION to answer with an approximate date.'
# category-5 options
CAT5_SUFFIX = " Select the correct answer: (a) {} (b) {}. "
