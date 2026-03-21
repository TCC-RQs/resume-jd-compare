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
Compare this resume to the job description.

Return:
- score (0–100)
- verdict: Strong Match / Possible Match / Weak Match
- summary (2–4 sentences)

Job Title: {body.jobTitle}
RQ Number: {body.rqNum}
Candidate: {body.candidateName}

JOB DESCRIPTION:
{body.jobDescription[:12000]}
""".strip()

    payload = {
        "model": "gpt-5-mini",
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
