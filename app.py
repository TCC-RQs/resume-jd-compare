import json
import os
import time

import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
COMPARE_SHARED_SECRET = os.environ.get("COMPARE_SHARED_SECRET")

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"


class CompareRequest(BaseModel):
    applicationId: str
    resumeUrl: str
    jobTitle: str
    rqNum: str
    jobDescription: str
    candidateName: str


@app.get("/")
def healthcheck():
    return {"ok": True}


@app.post("/compare")
def compare_resume(body: CompareRequest, x_compare_token: str = Header(None)):
    started = time.time()

    if x_compare_token != COMPARE_SHARED_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")

    print(f"[COMPARE] start applicationId={body.applicationId}")

    schema = {
        "type": "json_schema",
        "name": "resume_match_result",
        "schema": {
            "type": "object",
            "properties": {
                "score": {"type": "number"},
                "verdict": {
                    "type": "string",
                    "enum": ["Strong Match", "Possible Match", "Weak Match"]
                },
                "summary": {"type": "string"}
            },
            "required": ["score", "verdict", "summary"],
            "additionalProperties": False
        },
        "strict": True
    }

    instructions = f"""
You are an expert IT recruiter and ATS resume evaluator.

Compare the candidate's resume against the job description and assess how well the candidate matches the role.

Evaluate only information clearly supported by the resume. Do not assume the candidate has experience that is not stated or reasonably demonstrated.

SCORING CRITERIA:

1. Mandatory skills and requirements — 40%
2. Relevant responsibilities and hands-on experience — 25%
3. Required tools, technologies, platforms, and methodologies — 15%
4. Required years of experience and seniority — 10%
5. Industry, domain, public-sector, or organizational experience — 5%
6. Education and certifications — 5%

SCORING RULES:

- Give full credit when the resume clearly demonstrates the requirement.
- Give partial credit for closely related or transferable experience.
- Recognize equivalent terminology, tools, technologies, and responsibilities.
- Do not require exact keyword matches when the resume demonstrates the same capability.
- Do not give credit for unsupported claims.
- Penalize missing mandatory requirements more heavily than missing preferred requirements.
- Do not inflate the score because the candidate has extensive general experience.
- Score the candidate specifically for this job description.
- Use the entire 0–100 scoring range.

SCORE GUIDELINES:

- 90–100: Meets nearly all mandatory requirements with strong directly relevant experience.
- 80–89: Strong match with only minor gaps.
- 70–79: Good potential match with several manageable gaps.
- 60–69: Partial match with important gaps.
- 40–59: Weak match with substantial missing requirements.
- 0–39: Does not demonstrate most of the essential requirements.

VERDICT RULES:

- Strong Match: score of 80–100
- Possible Match: score of 60–79
- Weak Match: score of 0–59

SUMMARY FORMAT:

Write a concise assessment of 3–5 sentences, followed by a separate final line.

The assessment must:
1. State the candidate's strongest relevant qualifications.
2. Explain whether related or transferable experience helps close any gaps.
3. Provide a clear overall assessment of the candidate's suitability.
4. Clearly identify the candidate's most significant gaps, especially any mandatory requirements that are not demonstrated in the resume.

After the assessment, add a separate final line using exactly one of these formats:

Must haves: None missing

OR

Must haves: <comma-separated list of missing mandatory requirements>

For the "Must haves" line:

- Only list requirements that the job description explicitly identifies as mandatory, required, or must-have.
- Only list a requirement when it is not demonstrated in the resume.
- Do not list preferred, desirable, asset, optional, or nice-to-have qualifications.
- Do not treat a preferred qualification as mandatory.
- If the job description does not explicitly identify any mandatory requirements, write:
  Must haves: None explicitly identified
- If all explicitly mandatory requirements are demonstrated, write:
  Must haves: None missing

Do not include headings, bullet points, the numeric score, or the verdict inside the summary. Do not mention the candidate's name unless necessary.

Return:

- score: a number from 0 to 100
- verdict: Strong Match, Possible Match, or Weak Match
- summary: the structured 3–5 sentence assessment described above

Job Title: {body.jobTitle}
RQ Number: {body.rqNum}
Candidate: {body.candidateName}

JOB DESCRIPTION:
{body.jobDescription[:12000]}
""".strip()

    payload = {
        "model": "gpt-6.1-terra",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": instructions},
                    {"type": "input_file", "file_url": body.resumeUrl}
                ]
            }
        ],
        "text": {
            "format": schema
        }
    }

    try:
        print(f"[COMPARE] calling OpenAI applicationId={body.applicationId}")

        response = requests.post(
            OPENAI_RESPONSES_URL,
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=120
        )

        print(f"[COMPARE] OpenAI responded status={response.status_code} applicationId={body.applicationId}")

        if not response.ok:
            raise HTTPException(status_code=500, detail=f"OpenAI error: {response.text}")

        data = response.json()

        output_text = ""
        for item in data.get("output", []):
            if item.get("type") == "message":
                for c in item.get("content", []):
                    if c.get("type") == "output_text":
                        output_text = c.get("text")

        if not output_text:
            raise HTTPException(status_code=500, detail="No structured output returned by OpenAI")

        result = json.loads(output_text)

        print(f"[COMPARE] success applicationId={body.applicationId} total={round(time.time()-started,2)}s")

        return {
            "applicationId": body.applicationId,
            "score": result["score"],
            "verdict": result["verdict"],
            "summary": result["summary"]
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"[COMPARE] failed applicationId={body.applicationId} error={str(e)} total={round(time.time()-started,2)}s")
        raise HTTPException(status_code=500, detail=str(e))
