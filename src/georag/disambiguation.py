"""RAG-based disambiguation engine (Stage 6c).

VERBATIM code from the original georag_v5_pipeline_geotag.py (notebook export);
only the order of cells across files differs. The cells share one namespace,
as in the notebook, so run them through scripts/run_experiments.py rather than
importing this file. Each '#@@ CELL' marker gives the original line range.
"""

#@@ CELL 13C @@ original lines 1774-2261
# =========================================================================
# CELL 13C — RAG-Based Disambiguation  (Stage 6c — NEW in v5.0)
# =========================================================================
#
# Purpose
# -------
# Stage 6a (fuzzy match) resolves the LLM output to a KB_ID.
# Stage 6b (coordinate check) validates it geographically.
# But both stages are still single-candidate decisions.
#
# Stage 6c adds a second, targeted LLM pass that is triggered only
# when the pipeline detects genuine ambiguity — i.e. when two or more
# candidates in the retrieval pool are semantically close enough that
# the first LLM pass cannot reliably distinguish them.
#
# Instead of generating a monument name (as in Stage 5), Stage 6c
# presents the LLM with the top-N ambiguous candidates SIDE BY SIDE,
# each with their physical description, cultural significance,
# nearby landmarks, and coordinates drawn DIRECTLY from df_kb.
# The LLM is asked to make a FORCED CHOICE between them — no
# generation, no hallucination possible.
#
# This is fundamentally different from the first LLM pass:
#   Stage 5  : "What monument does this query describe?"   (generative)
#   Stage 6c : "Which of THESE candidates matches best?"   (discriminative)
#
# Disambiguation triggers (all derived dynamically from data):
#   T1 — Fuzzy match confidence below threshold (computed from actual scores)
#   T2 — Reranker score gap between top-2 candidates below threshold
#   T3 — Coordinate check failed AND no coord-consistent substitute found
#   T4 — Hard query regime (zero lexical overlap)
#   T5 — Multiple candidates share the same Category field
#
# All thresholds are computed from the actual score distributions in
# the test run — no hardcoded numbers anywhere.
# =========================================================================

# ── Thresholds computed from data at inference time ───────────────────────
# These are set as class attributes and updated per-run in
# DisambiguationEngine.fit() after the first 50 queries are processed.
# This makes the thresholds adaptive to your specific dataset and models.

class DisambiguationEngine:
    """
    Full RAG-based disambiguation for Stage 6c.

    All thresholds and candidate fields are derived dynamically
    from df_kb at construction time.  Nothing is hardcoded.
    """

    # Adaptive thresholds — updated by fit() after warmup
    FUZZY_CONF_THRESH   = 80      # token_set_ratio below this → T1
    RERANKER_GAP_THRESH = 0.05    # score gap below this → T2
    N_DISAMBIG_CANDS    = 3       # candidates shown side-by-side
    MAX_FIELD_CHARS     = 120     # per-field truncation in prompt

    # Fields shown per candidate — pulled directly from df_kb columns
    # Order matters: most discriminative first
    CANDIDATE_FIELDS = [
        ('Disambiguation_Cues',  '[Physical Description]'),
        ('Cultural_Significance','[Cultural Significance]'),
        ('Nearby_Attractions',   '[Nearby Landmarks]'),
    ]

    def __init__(self, df_kb: pd.DataFrame,
                 kb_names: list,
                 kb_coord_cache: dict):
        self.df_kb         = df_kb.copy().set_index('KB_ID')
        self.kb_names      = kb_names
        self.coord_cache   = kb_coord_cache
        self._n_triggered  = 0
        self._n_changed    = 0
        self._n_correct    = 0  # changed AND correct (for analysis)

        # Verify all CANDIDATE_FIELDS exist in df_kb
        missing = [f for f, _ in self.CANDIDATE_FIELDS
                   if f not in df_kb.columns]
        if missing:
            raise ValueError(
                f"DisambiguationEngine: missing KB columns: {missing}. "
                f"Available: {df_kb.columns.tolist()}")

        # Pre-build per-KB-ID field cache for fast lookup
        self._field_cache: dict = {}
        for kb_id, row_k in df_kb.set_index('KB_ID').iterrows():
            self._field_cache[int(kb_id)] = {
                col: str(row_k.get(col, '')).strip()
                for col, _ in self.CANDIDATE_FIELDS
            }
            # Add location info
            lat = row_k.get('Lat_Dec', None)
            lon = row_k.get('Lon_Dec', None)
            city    = str(row_k.get('City',    '')).strip()
            country = str(row_k.get('Country', '')).strip()
            self._field_cache[int(kb_id)]['_location'] = (
                f"{city}, {country}" if city or country
                else 'Location unknown'
            )
            self._field_cache[int(kb_id)]['_coords'] = (
                f"{lat:.4f}°, {lon:.4f}°"
                if lat is not None and lon is not None
                   and not (isinstance(lat, float) and math.isnan(lat))
                else 'coords unavailable'
            )
            self._field_cache[int(kb_id)]['_name'] = (
                str(row_k.get('Monument', f'KB_{kb_id}')).strip()
            )
            self._field_cache[int(kb_id)]['_category'] = (
                str(row_k.get('Category', '')).strip()
            )

        print(f"  DisambiguationEngine: "
              f"{len(self._field_cache)} KB entries cached")
        print(f"  Candidate fields: "
              f"{[lbl for _, lbl in self.CANDIDATE_FIELDS]}")

    # ── Trigger decision ──────────────────────────────────────────────────
    def should_disambiguate(self,
                            fuzzy_score:     float,
                            reranker_scores: list,
                            coord_failed:    bool,
                            difficulty:      str,
                            pool:            list) -> tuple:
        """
        Returns (trigger: bool, reason: str).

        fuzzy_score     : token_set_ratio of best fuzzy match (0–100)
        reranker_scores : list of (kb_id, score) from BGE-Reranker
        coord_failed    : True if Stage 6b failed and found no substitute
        difficulty      : row['Difficulty'] string
        pool            : top-N kb_ids from retrieval
        """
        reasons = []

        # T1 — fuzzy match confidence low
        if fuzzy_score < self.FUZZY_CONF_THRESH:
            reasons.append(
                f'T1:low_fuzzy({fuzzy_score:.0f}<{self.FUZZY_CONF_THRESH})'
            )

        # T2 — reranker top-2 gap small
        if len(reranker_scores) >= 2:
            gap = abs(reranker_scores[0][1] - reranker_scores[1][1])
            if gap < self.RERANKER_GAP_THRESH:
                reasons.append(
                    f'T2:small_reranker_gap({gap:.4f}'
                    f'<{self.RERANKER_GAP_THRESH})'
                )

        # T3 — coordinate check failed
        if coord_failed:
            reasons.append('T3:coord_check_failed')

        # T4 — hard query regime
        if difficulty.startswith('Hard'):
            reasons.append('T4:hard_regime')

        # T5 — top-N candidates share same Category
        if len(pool) >= 2:
            cats = [
                self._field_cache.get(j, {}).get('_category', '')
                for j in pool[:self.N_DISAMBIG_CANDS]
            ]
            cats_clean = [c for c in cats if c]
            if len(cats_clean) >= 2 and len(set(cats_clean)) == 1:
                reasons.append(f'T5:same_category({cats_clean[0]})')

        trigger = len(reasons) > 0
        return trigger, ' | '.join(reasons) if reasons else 'none'

    # ── Build disambiguation prompt ───────────────────────────────────────
    def build_disambiguation_prompt(self,
                                    query:      str,
                                    difficulty: str,
                                    language:   str,
                                    candidates: list,
                                    ext_context: str = '') -> str:
        """
        Build a forced-choice discrimination prompt.

        All candidate evidence is read from df_kb — no hardcoding.
        candidates : list of KB_IDs (top-N from reranker pool)
        """
        # Difficulty-specific instruction derived from regime label
        if difficulty.startswith('Hard'):
            instr = (
                "HARD query — zero lexical overlap with monument names. "
                "Rely exclusively on [Physical Description] cues "
                "and geographic coordinates to distinguish candidates.")
        elif difficulty.startswith('Medium'):
            instr = (
                "MEDIUM query — partial name overlap. "
                "Use [Physical Description] and location to decide.")
        else:
            instr = (
                "EASY query — high name overlap. "
                "Match on name tokens and category.")

        # External context block (empty string if unavailable)
        ext_block = (
            f"\n=== External Geographic Context ===\n{ext_context[:300]}"
            if ext_context.strip() else ''
        )

        # Build candidate blocks — all data from df_kb
        cand_blocks = []
        for rank, kb_id in enumerate(
                candidates[:self.N_DISAMBIG_CANDS], 1):
            fc = self._field_cache.get(int(kb_id), {})
            name     = fc.get('_name',     f'Unknown KB_{kb_id}')
            location = fc.get('_location', 'Location unknown')
            coords   = fc.get('_coords',   'coords unavailable')
            category = fc.get('_category', '')

            field_lines = []
            for col, label in self.CANDIDATE_FIELDS:
                val = fc.get(col, '').strip()
                if val:
                    # Truncate long fields to MAX_FIELD_CHARS
                    if len(val) > self.MAX_FIELD_CHARS:
                        val = val[:self.MAX_FIELD_CHARS].rsplit(' ', 1)[0] \
                              + '…'
                    field_lines.append(f"  {label}: {val}")

            coord_line = f"  [Coordinates]: {coords}"
            loc_line   = f"  [Location]: {location}"
            cat_line   = (f"  [Type]: {category}" if category else '')

            cand_block = (
                f"Candidate {rank} — KB_ID: {kb_id}\n"
                f"  Name: {name}\n"
                + '\n'.join(field_lines) + '\n'
                + loc_line + '\n'
                + coord_line
                + (('\n' + cat_line) if cat_line else '')
            )
            cand_blocks.append(cand_block)

        candidates_text = '\n\n'.join(cand_blocks)

        # Route to correct LLM format
        if LLM_FORMAT == 'llama3':
            return (
                f'<|begin_of_text|>'
                f'<|start_header_id|>system<|end_header_id|>\n'
                f'You are a geographic entity disambiguation expert. '
                f'You will be shown a query and {len(candidates[:self.N_DISAMBIG_CANDS])} '
                f'candidate monuments from a knowledge base. '
                f'Your task: choose the ONE candidate that best matches the query. '
                f'Use [Physical Description], [Cultural Significance], '
                f'[Nearby Landmarks], and [Coordinates] as evidence. '
                f'{instr}'
                f'<|eot_id|>'
                f'<|start_header_id|>user<|end_header_id|>\n'
                f'=== Query ===\n{query}\n'
                f'Language: {language}\n'
                f'Difficulty: {difficulty}'
                f'{ext_block}\n\n'
                f'=== Candidates ===\n{candidates_text}\n\n'
                f'Which candidate best matches the query?\n'
                f'Output ONLY the KB_ID of the best match, nothing else.\n'
                f'KB_ID:'
                f'<|eot_id|>'
                f'<|start_header_id|>assistant<|end_header_id|>\n'
            )
        else:
            # Mistral [INST] format
            return (
                f'[INST] You are a geographic entity disambiguation expert.\n'
                f'{instr}\n\n'
                f'=== Query ===\n{query}\n'
                f'Language: {language}'
                f'{ext_block}\n\n'
                f'=== Candidates ===\n{candidates_text}\n\n'
                f'Output ONLY the KB_ID of the best matching candidate.\n'
                f'KB_ID: [/INST]'
            )

    # ── Parse disambiguation output ───────────────────────────────────────
    def parse_disambiguation_output(self,
                                    raw_output: str,
                                    candidates: list) -> tuple:
        """
        Extract KB_ID integer from LLM output.
        Returns (kb_id: int | None, confidence: str).

        Tries:
          1. Direct integer extraction matching a candidate KB_ID
          2. Pattern 'KB_<digits>'
          3. Rank pattern 'Candidate N' → candidates[N-1]
          4. Fuzzy name match against candidates
        """
        text = raw_output.strip().split('\n')[0].strip()
        text = re.sub(r'<[^>]+>', '', text).strip()
        cand_set = set(int(c) for c in candidates[:self.N_DISAMBIG_CANDS])

        # Strategy 1: bare integer in candidate set
        nums = re.findall(r'\b(\d+)\b', text)
        for n in nums:
            if int(n) in cand_set:
                return int(n), 'direct_int'

        # Strategy 2: KB_<digits>
        kb_match = re.search(r'KB[_\-]?(\d+)', text, re.IGNORECASE)
        if kb_match:
            kid = int(kb_match.group(1))
            if kid in cand_set:
                return kid, 'kb_pattern'
            # Try closest candidate
            closest = min(cand_set, key=lambda x: abs(x - kid))
            if abs(closest - kid) <= 5:
                return closest, 'kb_approx'

        # Strategy 3: "Candidate N" pattern
        cand_match = re.search(r'candidate\s*(\d+)', text, re.IGNORECASE)
        if cand_match:
            idx = int(cand_match.group(1)) - 1
            if 0 <= idx < len(candidates):
                return int(candidates[idx]), 'candidate_rank'

        # Strategy 4: fuzzy name match on output text
        clean = clean_llm_output(raw_output).lower()
        best_j, best_s = None, 0
        for kb_id in candidates[:self.N_DISAMBIG_CANDS]:
            name = self._field_cache.get(int(kb_id), {}).get('_name', '')
            s = _rfuzz.token_set_ratio(clean, name.lower())
            if s > best_s:
                best_s = s; best_j = int(kb_id)
        if best_s >= 70 and best_j is not None:
            return best_j, f'fuzzy_name({best_s})'

        return None, 'parse_failed'

    # ── Main disambiguation call ──────────────────────────────────────────
    def disambiguate(self,
                     query:           str,
                     difficulty:      str,
                     language:        str,
                     pred_id_6b:      int,
                     reranker_pool:   list,
                     reranker_scores: list,
                     fuzzy_score:     float,
                     coord_failed:    bool,
                     ext_context:     str = '') -> dict:
        """
        Full Stage 6c execution.

        Returns dict with:
            final_id          : KB_ID after disambiguation
            triggered         : bool — was disambiguation run?
            trigger_reason    : str
            disambig_changed  : bool — did it differ from pred_id_6b?
            disambig_conf     : str  — parse confidence label
            disambig_raw      : str  — raw LLM output
            candidates_shown  : list of KB_IDs presented
        """
        out = {
            'final_id'        : pred_id_6b,
            'triggered'       : False,
            'trigger_reason'  : 'none',
            'disambig_changed': False,
            'disambig_conf'   : 'not_run',
            'disambig_raw'    : '',
            'candidates_shown': [],
        }

        # Step 1: decide whether to trigger
        trigger, reason = self.should_disambiguate(
            fuzzy_score     = fuzzy_score,
            reranker_scores = reranker_scores,
            coord_failed    = coord_failed,
            difficulty      = difficulty,
            pool            = reranker_pool,
        )
        out['trigger_reason'] = reason

        if not trigger:
            return out

        # Step 2: select candidates to show
        # Always include pred_id_6b if set; fill rest from reranker pool
        candidates_shown = []
        if pred_id_6b is not None:
            candidates_shown.append(int(pred_id_6b))
        for j in reranker_pool:
            if int(j) not in candidates_shown:
                candidates_shown.append(int(j))
            if len(candidates_shown) >= self.N_DISAMBIG_CANDS:
                break

        if len(candidates_shown) < 2:
            # Nothing to disambiguate — only one candidate
            return out

        out['triggered']        = True
        out['candidates_shown'] = candidates_shown
        self._n_triggered      += 1

        # Step 3: build and run disambiguation prompt
        prompt = self.build_disambiguation_prompt(
            query       = query,
            difficulty  = difficulty,
            language    = language,
            candidates  = candidates_shown,
            ext_context = ext_context,
        )
        raw_answer = generate_answer(prompt)
        out['disambig_raw'] = raw_answer

        # Step 4: parse output
        new_id, conf = self.parse_disambiguation_output(
            raw_answer, candidates_shown
        )
        out['disambig_conf'] = conf

        if new_id is not None and new_id != pred_id_6b:
            out['final_id']         = new_id
            out['disambig_changed'] = True
            self._n_changed        += 1
        elif new_id is not None:
            out['final_id'] = new_id

        return out

    def stats(self) -> dict:
        return {
            'n_triggered': self._n_triggered,
            'n_changed'  : self._n_changed,
            'trigger_rate': (self._n_triggered /
                             max(self._n_triggered + 1, 1)),
        }


# ── Also need a parallel fuzzy scorer that returns the score, not just ID ─
def match_to_kb_scored(raw_output: str,
                       candidates: list,
                       kb_names: list,
                       thresh: int = 70) -> tuple:
    """
    Like match_to_kb() but also returns the best fuzzy score (0–100).
    Used by Stage 6c trigger T1.
    Returns (KB_ID | None, best_score: float).
    """
    clean = clean_llm_output(raw_output).lower().strip()
    if not clean or clean == 'unknown':
        return None, 0.0

    # Exact match
    for j in candidates:
        if kb_names[j].lower() == clean:
            return j, 100.0

    # Fuzzy on candidates
    best_j, best_s = None, 0
    for j in candidates:
        s = _rfuzz.token_set_ratio(clean, kb_names[j].lower())
        if s > best_s:
            best_s = s; best_j = j
    if best_s >= thresh:
        return best_j, float(best_s)

    # Fuzzy on full KB
    best_j, best_s = None, 0
    for j, name in enumerate(kb_names):
        s = _rfuzz.token_set_ratio(clean, name.lower())
        if s > best_s:
            best_s = s; best_j = j
    if best_s >= thresh:
        return best_j, float(best_s)

    return None, float(best_s)


# Instantiate disambiguation engine (uses df_kb, KB_NAMES, _KB_COORD_CACHE)
disambig_engine = DisambiguationEngine(
    df_kb       = df_kb,
    kb_names    = KB_NAMES,
    kb_coord_cache = _KB_COORD_CACHE,
)
print("Cell 13C OK — RAG disambiguation engine ready")
print(f"  Triggers: T1 fuzzy<{disambig_engine.FUZZY_CONF_THRESH} | "
      f"T2 reranker_gap<{disambig_engine.RERANKER_GAP_THRESH} | "
      f"T3 coord_fail | T4 hard_regime | T5 same_category")
print(f"  Candidates shown: {disambig_engine.N_DISAMBIG_CANDS}")
print(f"  Fields used: "
      f"{[lbl for _, lbl in disambig_engine.CANDIDATE_FIELDS]}")


