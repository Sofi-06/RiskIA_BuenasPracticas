"""Explanation service: SHAP visuals + optional NL summaries via OpenAI."""

import os
import base64
from io import BytesIO
from typing import Dict, Optional
import pandas as pd
import shap
import matplotlib.pyplot as plt
from openai import OpenAI


class ExplanationService:
    """Generate SHAP plots and optional natural-language summaries."""

    def __init__(self, explainer, scaler, openai_api_key: Optional[str] = None):
        """Store explainer, scaler and (optional) OpenAI key."""
        self.explainer = explainer
        self.scaler = scaler
        self.openai_client = None

        if openai_api_key:
            try:
                self.openai_client = OpenAI(api_key=openai_api_key)
                print("🔑 OpenAI client initialized successfully.")
            except Exception as e:
                print(f"⚠️ Could not initialize OpenAI client: {e}")
                self.openai_client = None

    def generate_explanation(
        self,
        features: Dict[str, float],
        feature_names: list,
        probability: float,
        risk_level: str
    ) -> Optional[Dict]:
        """Return dict with SHAP plot HTML and text explanation or None."""
        try:
            # Prepare data
            df = pd.DataFrame([features], columns=feature_names)
            scaled_df = pd.DataFrame(
                self.scaler.transform(df),
                columns=feature_names
            )

            # Calculate SHAP values
            shap_values = self.explainer(scaled_df)
            shap_instance = shap_values[0]

            # Generate visualizations
            return {
                "waterfall_plot_html": self._generate_waterfall(shap_instance),
                "decision_plot_html": self._generate_decision_plot(
                    self.explainer.expected_value,
                    shap_instance.values,
                    scaled_df.iloc[0]
                ),
                "summary_plot_html": self._generate_summary_plot(
                    shap_values,
                    scaled_df
                ),
                "force_plot_html": self._generate_force_plot(
                    self.explainer.expected_value,
                    shap_instance.values,
                    scaled_df.iloc[0]
                ),
                "text_explanation": self._generate_natural_language_explanation(
                    shap_instance,
                    probability,
                    risk_level
                )
            }
        except Exception as e:
            print(f"❌ Error generating explanation: {e}")
            return None

    def _fig_to_base64(self, fig) -> str:
        """Encode matplotlib figure as base64 PNG string."""
        buf = BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _generate_waterfall(self, shap_instance) -> str:
        """Return HTML <img> for SHAP waterfall plot."""
        fig, _ = plt.subplots()
        shap.plots.waterfall(shap_instance, max_display=10, show=False)
        plt.title("Impact of Each Factor on Prediction")
        img_base64 = self._fig_to_base64(fig)
        return f'<img src="data:image/png;base64,{img_base64}" class="img-fluid" alt="SHAP Waterfall">'

    def _generate_decision_plot(self, expected_value, shap_values, features) -> str:
        """Return HTML <img> for SHAP decision plot."""
        fig, _ = plt.subplots()
        shap.decision_plot(expected_value, shap_values, features, show=False)
        plt.title("Model Decision Path")
        img_base64 = self._fig_to_base64(fig)
        return f'<img src="data:image/png;base64,{img_base64}" class="img-fluid" alt="SHAP Decision">'

    def _generate_summary_plot(self, shap_values, features_df) -> str:
        """Return HTML <img> for SHAP summary plot."""
        fig, _ = plt.subplots()
        shap.summary_plot(shap_values, features_df, plot_type="bar", show=False)
        plt.title("Global Feature Importance")
        img_base64 = self._fig_to_base64(fig)
        return f'<img src="data:image/png;base64,{img_base64}" class="img-fluid" alt="SHAP Summary">'

    def _generate_force_plot(self, expected_value, shap_values, features) -> str:
        """Return interactive SHAP force plot HTML (includes JS)."""
        force_plot = shap.force_plot(
            expected_value,
            shap_values,
            features,
            show=False
        )
        return shap.getjs() + force_plot._repr_html_()

    def _generate_natural_language_explanation(
        self,
        shap_instance,
        probability: float,
        risk_level: str
    ) -> str:
        """Create an NL explanation via OpenAI; returns HTML text or message."""
        if not self.openai_client:
            return "Natural language explanation unavailable. Please configure OPENAI_API_KEY."

        # Extract feature impacts
        feature_impacts = [
            {
                "name": shap_instance.feature_names[i],
                "value": shap_instance.data[i],
                "impact": shap_instance.values[i]
            }
            for i in range(len(shap_instance.feature_names))
        ]
        feature_impacts.sort(key=lambda x: abs(x['impact']), reverse=True)

        # Build prompt
        prompt = self._build_explanation_prompt(
            probability,
            risk_level,
            feature_impacts[:5]
        )

        try:
            # ✅ Nueva sintaxis SDK >= 1.0
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a senior credit analyst who translates complex data into practical advice."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
            )

            # Cambió la estructura: usar response.choices[0].message.content
            text = response.choices[0].message.content
            return self._format_explanation_html(text)

        except Exception as e:
            print(f"❌ OpenAI API error: {e}")
            return "Error generating natural language explanation."

    def _build_explanation_prompt(
        self,
        probability: float,
        risk_level: str,
        top_features: list
    ) -> str:
        """Assemble prompt text for the OpenAI request."""
        prompt_parts = [
            "You are a senior credit analyst interpreting a machine learning model (based on SHAP) for a client. Your tone should be clear, expert, and constructive. Respond in Spanish.",
            f"The analysis has concluded. The default probability is **{probability:.2f}%**, classified as **{risk_level}** risk level.",
            "\nBelow are the SHAP influence values the model used. Negative impact reduces risk, positive increases it:"
        ]

        for f in top_features:
            prompt_parts.append(
                f"- Feature: {f['name']}, Risk Impact: {f['impact']:.3f}"
            )

        prompt_parts.append(
            "\n\nINSTRUCTIONS:\n"
            "1. **Expert Diagnosis:** Start by confirming the risk level. Then explain *why* we reached that conclusion, interpreting the 'story' the data tells. Mention the 2-3 most determinant factors.\n"
            "2. **Action Plan:** Based on factors that increased risk, offer a clear action plan with 2-3 specific recommendations.\n"
            "3. **Conclusion:** End with a constructive note.\n"
            "Format the response using Markdown headers (e.g., '### Analysis Diagnosis')."
        )

        return "\n".join(prompt_parts)

    def _format_explanation_html(self, text: str) -> str:
        """Convert simple markdown to styled HTML for display."""
        import re

        # Remove asterisks
        text = text.replace('**', '')

        # Convert Markdown headers to styled HTML
        text = re.sub(
            r'### (.*?)\n',
            r'<h6 style="font-weight:600;margin-top:16px;color:#17a2b8;font-size:1.15rem;letter-spacing:0.5px;">\1</h6>',
            text
        )

        # Convert newlines to <br>
        text = text.replace('\n', '<br>')

        # Convert numbered lists to HTML lists
        text = re.sub(r'(\d+)\. ', r'<li>', text)
        text = re.sub(
            r'(<li>.*?</li>)+',
            lambda m: f'<ol style="margin-left:18px;padding-left:8px;background:#f7f8fa;border-radius:8px;margin-bottom:12px;">{m.group(0)}</ol>',
            text, flags=re.DOTALL
        )

        # Highlight keywords
        text = re.sub(
            r'(riesgo|diagnóstico|recomendaciones|acción|conclusión)',
            r'<span style="color:#17a2b8;font-weight:600;">\1</span>',
            text,
            flags=re.IGNORECASE
        )

        # Clean extra line breaks
        text = text.replace('<br><br>', '<br>')

        return text
