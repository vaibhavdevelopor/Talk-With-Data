"""Clean Data page for Ask With Data AI.

Handles the LLM-driven data cleaning workflow:
  1. Preview each pending file
  2. AI analysis of anomalies
  3. User instructions input
  4. LLM generates a custom_clean() function
  5. Apply cleaning + load into DuckDB
"""

import html
import re
import pandas as pd
import streamlit as st
from cleaner import clean_dataframe
from services.database import get_schema
from services.llm import transcribe_audio


def _add_spoken_instructions(client, filename: str) -> None:
    """Callback for the cleaning-page mic: transcribe and append to the text box.

    Runs as a widget callback (before the page re-renders), which is the only
    point where Streamlit allows changing the text area's value.
    """
    audio = st.session_state.get(f"clean_audio_{filename}")
    if audio is None:  # recording was cleared
        return
    msg_key = f"clean_voice_msg_{filename}"
    try:
        text = transcribe_audio(client, audio)
    except Exception as e:
        st.session_state[msg_key] = (
            "warning", f"Couldn't transcribe the recording ({e}). Please try again or type instead."
        )
        return
    if not text:
        st.session_state[msg_key] = ("info", "I didn't catch that. Please try recording again.")
        return
    box_key = f"clean_input_{filename}"
    existing = (st.session_state.get(box_key) or "").strip()
    st.session_state[box_key] = f"{existing} {text}".strip()
    st.session_state[msg_key] = (
        "success", "Added your spoken instructions to the box. Check them, then click Apply & Load Table."
    )


def _describe_column_types(df) -> str:
    """Return a readable column-type summary, e.g. '15 text · 3 decimal · 2 integer'."""
    counts = {}
    for dtype in df.dtypes:
        if pd.api.types.is_bool_dtype(dtype):
            label = "yes/no"
        elif pd.api.types.is_integer_dtype(dtype):
            label = "integer"
        elif pd.api.types.is_float_dtype(dtype):
            label = "decimal"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            label = "date"
        else:
            label = "text"
        counts[label] = counts.get(label, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])
    return " · ".join(f"{n} {label}" for label, n in ordered)


def render_clean_page(client, model_name: str) -> None:
    """Render the Clean Data page."""
    has_pending = bool(st.session_state.pending_files)

    if not has_pending:
        st.markdown("""
        <div class="empty-state">
          <div class="icon">✅</div>
          <h3>All files are clean</h3>
          <p>No pending files to clean. Navigate to Insights or Ask AI to explore your data.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    st.markdown("""
    <div class="section-title">
      🧹 Data Cleaning Studio <span class="section-badge">Required</span>
    </div>
    <p style="color:var(--muted);font-size:0.88rem;margin-bottom:1.2rem;">
      Review each file below, tell the AI how to handle anomalies, then load it into the query engine.
    </p>
    """, unsafe_allow_html=True)

    for filename, df in list(st.session_state.pending_files.items()):
        st.markdown(f"""
        <div class="card card-violet">
          <div class="insight-header">
            <div class="insight-num">📄</div>
            <strong>{filename}</strong>
            <span class="stat-chip amber" style="margin-left:auto;font-size:0.73rem;padding:4px 10px;">
              {len(df):,} rows · {len(df.columns)} cols
            </span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander(f"Preview & Clean — {filename}", expanded=True):
            # Quick stats (one row of chips above a full-width preview)
            null_count = int(df.isnull().sum().sum())
            null_chip = (
                f'<div class="stat-chip rose">⚠ {null_count:,} nulls</div>' if null_count
                else '<div class="stat-chip emerald">✓ No nulls</div>'
            )
            st.markdown(
                '<div class="stat-row">'
                f'<div class="stat-chip emerald">✓ {len(df.columns)} columns</div>'
                f'{null_chip}'
                f'<div class="stat-chip cyan">{_describe_column_types(df)}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            # Quick preview (full width so more columns are visible)
            st.dataframe(df.head(5), width="stretch")

            # AI cleaning analysis
            if filename not in st.session_state.cleaning_questions:
                with st.spinner(f"🧠 Analyzing {filename}…"):
                    null_counts = df.isnull().sum()
                    null_summary = (
                        null_counts[null_counts > 0].to_string() if null_counts.any() else "None"
                    )
                    schema_str = (
                        f"Rows: {len(df):,}\n\n"
                        "Columns and Data Types:\n" + str(df.dtypes)
                        + "\n\nMissing values per column (exact counts for the whole file):\n" + null_summary
                        + "\n\nDuplicate rows: " + str(int(df.duplicated().sum()))
                        + "\n\nSample Data (first 10 rows):\n" + df.head(10).to_string()
                    )
                    system_prompt = (
                        "You are a Data Cleaning Expert inside a data app. Analyze the dataframe schema, the exact "
                        "missing-value and duplicate counts, and the sample data. Identify problems such as missing "
                        "values (including placeholders like '.', '?', 'N/A'), incorrect data types, currency or "
                        "percentage strings that should be numeric (e.g. '$1,200'), and date strings that need "
                        "conversion. For dates, state the format you see in the samples, e.g. month/day/year "
                        "(%m/%d/%Y) or day/month/year (%d/%m/%Y).\n\n"
                        "IMPORTANT: The user does NOT write code. The app automatically generates and runs the "
                        "cleaning code from the user's plain-English instruction. Never write code, never offer "
                        "code snippets, and never say you will provide code.\n\n"
                        "Reply in this format, plain text, brief:\n"
                        "Issues found:\n"
                        "- one short line per issue, naming the column\n\n"
                        "Suggested instruction (copy and paste this into the box below):\n"
                        "\"one or two plain-English sentences that fix every issue above, naming columns and, "
                        "for dates, the exact format\"\n\n"
                        "Finish with one short line saying the user can edit the suggestion or write their own."
                    )
                    try:
                        response = client.chat.completions.create(
                            model=model_name,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user",   "content": schema_str},
                            ],
                            temperature=0.3,
                        )
                        st.session_state.cleaning_questions[filename] = response.choices[0].message.content
                    except Exception as e:
                        st.session_state.cleaning_questions[filename] = f"Could not analyze data: {e}"

            # Escape the AI's text (so things like "<NA>" show up) and keep its line
            # breaks; built on one line so Markdown can't break the HTML block.
            analysis_html = html.escape(
                st.session_state.cleaning_questions.get(filename, "")
            ).replace("\n", "<br>")
            st.markdown(
                '<div class="card card-cyan" style="margin-top:0.8rem;">'
                '<div style="font-size:0.82rem;color:var(--cyan-lt);font-weight:600;margin-bottom:6px;">🤖 AI Analysis</div>'
                f'<div style="font-size:0.88rem;line-height:1.6;">{analysis_html}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            user_instruction = st.text_area(
                "Your cleaning instructions",
                key=f"clean_input_{filename}",
                placeholder="e.g. Drop rows with nulls, strip $ from revenue column, convert date to datetime…",
            )

            # 🎙️ Speak instead of typing: the transcription is added to the box above
            st.audio_input(
                "🎙️ Or speak your instructions",
                key=f"clean_audio_{filename}",
                on_change=_add_spoken_instructions,
                args=(client, filename),
                width=420,
            )
            voice_msg = st.session_state.pop(f"clean_voice_msg_{filename}", None)
            if voice_msg:
                level, text = voice_msg
                getattr(st, level)(text)

            if st.button("⚡ Apply & Load Table", key=f"clean_btn_{filename}"):
                if user_instruction:
                    with st.spinner("Executing cleaning pipeline…"):
                        schema_for_cleaning = (
                            "Columns and Data Types:\n" + str(df.dtypes)
                            + "\n\nSample Data:\n" + df.head(10).to_string()
                        )
                        cleaning_prompt = f"""
You are a strict code generator. Generate a python function named `custom_clean` that takes a pandas DataFrame `df` as input and returns the cleaned DataFrame.
Apply the user's instructions to clean the data.
User Instructions: "{user_instruction}"
if user says do as you like then do as you think is best for the data and you can use your insights:{st.session_state.cleaning_questions.get(filename, '')}. only use this if the user wants you to do like you suggested.

Data Schema & Sample:
{schema_for_cleaning}

Rules:
1. You MUST use only Pandas and standard Python libraries (re, numpy). `import pandas as pd`, `import numpy as np`, `import re` inside the function.
2. Return the function strictly inside ```python ... ``` block. No other text.
3. Be robust and handle missing columns gracefully if requested.
"""
                        max_retries = 3
                        attempt = 0
                        success = False
                        error_msg = ""

                        while attempt < max_retries and not success:
                            prompt_to_send = cleaning_prompt
                            if error_msg:
                                prompt_to_send += f"\n\nPrevious attempt failed with error: {error_msg}. Please fix the python code."
                            try:
                                code_response = client.chat.completions.create(
                                    model=model_name,
                                    messages=[{"role": "user", "content": prompt_to_send}],
                                    temperature=0.1,
                                )
                                code_str = code_response.choices[0].message.content
                                code_match = re.search(r"```python(.*?)```", code_str, re.DOTALL | re.IGNORECASE)
                                if code_match:
                                    python_code = code_match.group(1).strip()
                                    local_vars = {}
                                    exec(python_code, globals(), local_vars)
                                    custom_clean = local_vars["custom_clean"]
                                    cleaned_df = custom_clean(df.copy())
                                    cleaned_df = clean_dataframe(cleaned_df)

                                    table_name = re.sub(r"[^a-zA-Z0-9_]", "_", filename.split(".")[0]).lower()
                                    original_table_name = table_name
                                    counter = 1
                                    while table_name in st.session_state.table_schemas:
                                        table_name = f"{original_table_name}_{counter}"
                                        counter += 1

                                    st.session_state.duckdb_conn.register(table_name, cleaned_df)
                                    st.session_state.table_schemas[table_name] = get_schema(
                                        st.session_state.duckdb_conn, table_name
                                    )
                                    st.session_state.data_loaded_files.add(filename)
                                    del st.session_state.pending_files[filename]
                                    st.session_state.insights_data = None  # reset insights for new data
                                    st.session_state.messages.append({
                                        "role": "assistant",
                                        "content": f"✅ `{filename}` cleaned and loaded as table **`{table_name}`**. Ready to analyze!",
                                    })
                                    st.session_state.active_page = "insights"
                                    st.rerun()
                                    success = True
                                else:
                                    error_msg = "No python code block found."
                                    attempt += 1
                            except Exception as e:
                                error_msg = str(e)
                                attempt += 1

                        if not success:
                            st.markdown("""
                            <div class="card" style="border-color:rgba(244,63,94,0.4);background:rgba(244,63,94,0.06);">
                              <strong style="color:#F87171;">⚠️ Cleaning could not be applied</strong><br/>
                              <span style="font-size:0.85rem;color:var(--muted);">
                                Try rephrasing your instructions with more specific column names and actions.
                              </span>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.warning("Please describe how you'd like to clean this data.")

    if has_pending:
        st.stop()
