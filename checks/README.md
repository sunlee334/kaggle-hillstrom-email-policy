# How many customers can receive email?

For an eligible roster of size `n` and an integer percentage `p`, the policy reserves exactly `floor(n × p / 100)` contacts. For example, 25% of 32,000 gives 8,000 contacts. At 75% of seven, the limit is five.

## Scope

The [Lean model](../lean/Model/Budget.lean) describes `contact_count` in [study.py](../study.py) at commit `e13146f`. Both the budget analysis and the comparison with past spending use this function. Both inputs are arbitrary-precision integers. For every such pair, Lean proves that the model rejects a negative roster or a percentage outside 0 to 100. Otherwise it returns the largest whole number within the budget, between zero and the roster size. A rejected pair corresponds to a Python `ValueError`.

This is a proof of the arithmetic model. Python tests separately cover non-integer inputs, ranking, ties, the two revenue components, and their sum. The proof cannot establish that a campaign increases revenue. No separate independent review of the proof specification was performed.

## Evidence

The Lean kernel rechecked all 19 declarations with no unfinished proofs or added axioms. All eight deliberate changes to the model caused existing checks or proofs to fail. This detects the injected errors without establishing the truth or falsity of every altered statement. The bounded check enumerated 10,609 input pairs from −1 through 101.

The Python function matched [24 boundary cases and 256 generated cases](../tests/budget_vectors.csv) from the model, as well as [10 independent examples](budget_cases.json). The Python comparison covers only these examples. The largest fixture needs 257 bits.

## Repeat the checks

Activate the virtual environment at the repository root. The Python tests run without Lean. To repeat the proof, set `SKILL` to the absolute path of the `formal-verify` directory in your `agent-formal-verify` installation.

```bash
bash "$SKILL/scripts/setup.sh" lean "$PWD/lean"
bash "$SKILL/scripts/lean-check.sh" "$PWD/lean"
python "$SKILL/scripts/complete.py" lean/Model/Budget.lean --new --no-fixes \
  --contract checks/budget_cases.json ad2f8a48312ecce541b01b3d767ccb066912b424327f0d7d9c5dcf11f75a7ea2 \
  -- python -B -m checks.budget_probe
python -m pytest -q -W error
```

The verification run reported `SUMMARY 8 of 8 mutations detected`, `CONTRACT PASS`, and `COMPLETE`.
