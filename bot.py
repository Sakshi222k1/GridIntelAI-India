"""GenAI assistant: Gemini 3.5 with tool-use over the forecasting engine (agentic - it calls the engine to answer)."""
from __future__ import annotations
import json
import os
import pandas as pd
from google import genai
from google.genai import types
from config import DEFAULT_MODEL

SYSTEM = """You are the analyst assistant inside an electricity-demand forecasting app.
Use the tools to get facts - never invent numbers. Forecast values are in MW for the selected
balancing authority. Explain in plain business language: what drives the forecast (temperature, time of day,
weekday/weekend), how uncertain it is (the 90% interval), and what a planner should do. When asked 'what if'
about weather, call what_if_temperature. Be concise (under ~150 words unless asked for more)."""

GEMINI_TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_forecast_summary",
                description="Summary of the current demand forecast: peak, trough, mean, daily peaks, interval width, temperature.",
                parameters=types.Schema(type="OBJECT", properties={}),
            ),
            types.FunctionDeclaration(
                name="get_model_leaderboard",
                description="Top models from the tournament of 100+ candidates, with error metrics and the ensemble weights.",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={"top_n": types.Schema(type="INTEGER", description="Number of top models to return (default 5)")},
                ),
            ),
            types.FunctionDeclaration(
                name="what_if_temperature",
                description="Re-run the forecast with the future temperature shifted by delta_c degrees Celsius (e.g. +5 heatwave, -8 cold snap).",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={"delta_c": types.Schema(type="NUMBER", description="Temperature shift in degrees Celsius")},
                    required=["delta_c"],
                ),
            ),
            types.FunctionDeclaration(
                name="get_recent_history",
                description="Statistics of actual demand over the last N days (mean, peak, same-hour comparison).",
                parameters=types.Schema(
                    type="OBJECT",
                    properties={"days": types.Schema(type="INTEGER", description="Number of past days (default 7)")},
                ),
            ),
        ]
    )
]


class ForecastBot:
    def __init__(self, engine, forecast: pd.DataFrame, region_name: str, tz: str, api_key: str | None = None):
        self.engine, self.fc, self.region, self.tz = engine, forecast, region_name, tz
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.future_temp = forecast["temp"]

    # --------------------------------------------------------------- tools
    def _loc(self, ts):
        return ts.tz_convert(self.tz).strftime("%a %d %b %H:%M")

    def _summ(self, fc: pd.DataFrame) -> dict:
        pk, tr = fc["forecast"].idxmax(), fc["forecast"].idxmin()
        daily = fc["forecast"].groupby(fc.index.tz_convert(self.tz).date).max()
        return dict(region=self.region, horizon_hours=len(fc), unit="MW",
                    peak=dict(time_local=self._loc(pk), value=round(fc.loc[pk, "forecast"]),
                              lower90=round(fc.loc[pk, "lower"]), upper90=round(fc.loc[pk, "upper"])),
                    trough=dict(time_local=self._loc(tr), value=round(fc.loc[tr, "forecast"])),
                    mean=round(fc["forecast"].mean()),
                    daily_peak={str(k): round(v) for k, v in daily.items()},
                    avg_interval_width=round((fc["upper"] - fc["lower"]).mean()),
                    temp_c=dict(min=round(fc["temp"].min(), 1), max=round(fc["temp"].max(), 1)))

    def run_tool(self, name: str, args: dict) -> dict:
        e = self.engine
        if name == "get_forecast_summary":
            return self._summ(self.fc)
        if name == "get_model_leaderboard":
            n = int(args.get("top_n", 5))
            lb = e.leaderboard.head(n)[["model", "MAE", "MAPE", "skill_vs_naive_%"]].round(2)
            return dict(n_candidates=e.n_candidates, top=lb.to_dict("records"),
                        ensemble_weights={m: round(w, 3) for m, w in e.members})
        if name == "what_if_temperature":
            d = float(args["delta_c"])
            alt = e.predict(self.future_temp + d)
            base, new = self._summ(self.fc), self._summ(alt)
            return dict(delta_c=d, baseline=base, scenario=new,
                        peak_change_pct=round((new["peak"]["value"] / base["peak"]["value"] - 1) * 100, 1),
                        mean_change_pct=round((new["mean"] / base["mean"] - 1) * 100, 1))
        if name == "get_recent_history":
            h = e.hist["demand"].iloc[-int(args.get("days", 7)) * 24:]
            return dict(days=int(args.get("days", 7)), mean=round(h.mean()), peak=round(h.max()),
                        peak_time_local=self._loc(h.idxmax()), min=round(h.min()))
        return {"error": "unknown tool"}

    # --------------------------------------------------------------- chat
    def ask(self, question: str, history: list[dict] | None = None) -> str:
        if not self.api_key:
            return self.offline(question)

        client = genai.Client(api_key=self.api_key)
        contents: list[types.Content] = []
        for m in (history or []):
            role = "model" if m["role"] == "assistant" else "user"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM,
            tools=GEMINI_TOOLS,
            max_output_tokens=900,
        )

        for _ in range(6):
            r = client.models.generate_content(model=self.model, contents=contents, config=config)
            if not r.function_calls:
                return r.text or "No response generated."

            contents.append(r.candidates[0].content)
            fn_parts = []
            for fc in r.function_calls:
                result_dict = self.run_tool(fc.name, dict(fc.args or {}))
                fn_parts.append(
                    types.Part.from_function_response(name=fc.name, response=result_dict)
                )
            contents.append(types.Content(role="user", parts=fn_parts))

        return "Sorry, I could not complete that analysis."

    def offline(self, q: str) -> str:
        """Rule-based fallback when no API key is set (keeps the app demo-able)."""
        s = self._summ(self.fc)
        ql = q.lower()
        if any(w in ql for w in ("what if", "heat", "cold", "degrees")):
            import re
            m = re.search(r"[-+]?\d+", ql)
            d = float(m.group()) if m else 5.0
            if "cold" in ql and d > 0:
                d = -d
            r = self.run_tool("what_if_temperature", {"delta_c": d})
            return f"With temperatures shifted by {d:+.0f} degC, peak demand changes {r['peak_change_pct']:+.1f}% and average demand {r['mean_change_pct']:+.1f}%."
        if "model" in ql or "algorithm" in ql:
            r = self.run_tool("get_model_leaderboard", {"top_n": 3})
            return f"Best of {r['n_candidates']} candidates: {r['top'][0]['model']} (MAPE {r['top'][0]['MAPE']}%)."
        p = s["peak"]
        return (f"Peak demand is expected {p['time_local']}: about {p['value']:,} MW "
                f"(90% range {p['lower90']:,}-{p['upper90']:,}). Mean {s['mean']:,} MW. "
                "(Offline mode - set GEMINI_API_KEY for the full GenAI assistant.)")
