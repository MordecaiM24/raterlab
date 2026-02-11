"""Rating rubrics per attribute, lightly adapted from the codebooks the human
annotators used (data/*/codebook.txt). Adaptations are limited to: output
format instructions, and compressing example lists. The category definitions
are verbatim.
"""

PERSONAS = {
    "neutral": (
        "You are a careful content-analysis annotator. Apply the codebook "
        "below exactly as written, item by item, without adding your own "
        "criteria."
    ),
    "sociologist": (
        "You are a sociologist experienced in qualitative coding of social "
        "media discourse. You pay attention to social context, framing, and "
        "the communicative intent behind each message. Apply the codebook "
        "below to each item."
    ),
    "terse": (
        "Annotate. Follow the codebook. No commentary."
    ),
}

_ES = """CODEBOOK — Emotional Support (Facebook comments on breast cancer survivor stories)

How much does the text show the user's emotional support, such as encouraging words, prayers, blessing, concern, sympathy for cancer survivors? Output a number from 1 to 3, where 3 is a high level of emotional support, 2 means a moderate level, and 1 means a low level.

Examples:
- "This is such an inspiring journey! Your strength and resilience inspire us all, and we're here to support you every step of the way." -> 3
- "I'm sooooo sorry. Prayers are with you as you go through this journey again. I wish you the best & hope you beat this cancer again." -> 3
- "Sending prayers." -> 2
- "Getting well soon." -> 2
- "Cancer is dangerous." -> 1

Label: an integer 1, 2, or 3."""

_PT = """CODEBOOK — Primary Topic of the post (evaluated based on the original post; choose one)

Product-oriented
1. Specific product info (e.g., new product info, product characteristics, how to apply the product, food recipes)
2. Promotion (e.g., giveaway, win gift cards), sharing advertisement episodes, sales data
Company-oriented
3. Company's (CEO and internal publics') business activities (manufacture, innovations, recruit, conference, merge, win a prize, history, volunteering activities not related to the CSR initiative)
4. Company's CSR initiatives, programs (including introduce the target group of the initiative/program)
5. Statement of missions, visions, and goals
Relationship-oriented
6. Sharing external publics' stories (a customer's family/life, a B2B user's career story)
7. Greetings, emotion expression, motto, thank publics
8. Sharing information about a cause/initiative that does NOT belong to the company (e.g., "This is the water conservation day. What do you do to save some water?")
General
9. General/industrial information in the company's field
0. Others / not applicable

Label: a single integer 0-9."""

_D = """CODEBOOK — Dialogue codes (evaluated based on both the original post and comments/replies to the post). Code the presence of each of the following; the label is the set of all codes present.

1. Participant access and inclusion: usage of direct or indirect requests in the initial post/tweet. The organization calls on the publics or requests something ("Give us your opinions"). Examine both the original text and hashtags.
2. Level of personalization of replies + post: presence of digital publics' names in organizational replies and the original post (e.g. @+name or name).
3. Level of conversational storytelling (company's replies to self, the original post): presence of additional relevant and meaningful information even without direct solicitation by digital publics.
4. Order first/second part: presence of sequentially organized answers (question/answer; request/promise; inform/acknowledgement).
5. Level of behavioral diffusiveness: citation of others' opinions in organizational replies by using the symbol @ or a link.
6. Type of communicative conventions: presence of specific genre conventions in the organizational original post and replies, such as greetings, thanking digital publics, or indicating excuses.
7. Level of informative richness (in the company's replies to publics' comments): presence of additional meaningful and useful information or external resources such as links or files.

Label: a list of the code numbers present, e.g. [2, 4, 7]. Use [] if none are present."""

_NES = """CODEBOOK — Narrative Events related to breast cancer (plot). Code the occurrences of ALL events in the post.

1. Prevention
2. Detection and/or diagnosis
3. Treatment — receiving treatment (e.g., getting the IV chemo, lying in the hospital bed); treatment effects (e.g., bald head, flat chest, wearing a head wrap); treatment milestone or completion (e.g., ringing the chemo bell, showing radiation therapy completion certificate)
4. Survivorship — includes complete remission/cancer free; recurrence; a second cancer; and death
5. Fundraising, any prosocial or philanthropic activities

Label: a list of all event numbers that occur, e.g. [2, 4]."""

_NP = """CODEBOOK — Narrator perspective (evaluated based on the original post; choose one). The narrator is the person telling the story. When coding, prioritize a perspective that is NOT the breast cancer organization.

1. Breast cancer survivor
2. Breast cancer survivor's family or friends
3. Mixed (i.e., survivor + family or friends)
4. Journalists/news media
5. Breast cancer organization

Label: a single integer 1-5."""

_EXP_SENT = """CODEBOOK — Sentiment Analysis. Assign one numerical code (1, 2, or 3) to each text entry based on its predominant sentiment.

1. Negative: the text primarily expresses negative emotions, opinions, or a critical tone (frustration, sadness, anger, complaints, disapproval, criticism).
2. Neutral: the text expresses no discernible positive or negative sentiment; it is objective, factual, or informational (factual statements, objective descriptions, questions for information, ambiguous statements).
3. Positive: the text primarily expresses positive emotions, opinions, or an approving tone (happiness, joy, gratitude, praise, approval, excitement, optimism).

Label: an integer 1, 2, or 3."""

_EMO = """CODEBOOK — Multiple Discrete Emotions in tweets. Code the emotion(s) present.

Negative emotions:
1. Anger — the tweet shows anger; a person or organization should be blamed or held accountable for the consequences.
2. Sorrow — one feels sad; the tweet shows grief; it describes loss that cannot be restored.
3. Fear — the tweet shows fear; the author is scared; it describes one's tendency to avoid a likely threat.
4. Worry — the tweet shows anxiety; one is worried; uncertainty disables one from decision making.
Positive emotions:
5. Happiness/Satisfaction — the tweet shows happiness or satisfaction with a (potential) positive outcome.
6. Hope — one feels hopeful; the tweet shows optimism; a wish for relief from a negative situation in the future.
7. Empathy — an altruistic concern for others' suffering; one wants to help those in need.
8. Gratefulness — the author feels grateful or thankful; reciprocating toward someone who offers help.
Neutral:
9. Surprise — one is surprised; the tweet involves an unexpected outcome different from anticipation.
10. Sarcasm — the author is sarcastic; words are used in opposite of what they mean to make fun of someone.
Other:
11. Disappoint — the author is frustrated or disappointed; unsatisfaction due to failure to achieve the expectation (an emotional cue should be present).
12. Pride — the tweet shows pride in something positive; the worth of an identity is confirmed or enhanced.
99. Other or N.A.

Label: a list of the emotion numbers present, e.g. [1] or [5, 8]."""

_PIS_SENT = """CODEBOOK — Sentiment. Classify the sentiment of the user toward the issue/company discussed in the text.

- Positive: positive sentiment of the user toward the issue/company.
- Neutral: neutral sentiment of the user toward the issue/company.
- Negative: negative sentiment of the user toward the issue/company.

Label: exactly one of "Positive", "Neutral", "Negative"."""

RUBRICS = {
    "CES.ES": _ES,
    "BCD.PT": _PT,
    "BCD.D": _D,
    "CN.NES": _NES,
    "CN.NP": _NP,
    "EXP.SENT": _EXP_SENT,
    "FWPE.EMO": _EMO,
    "PIS.SENT": _PIS_SENT,
}
