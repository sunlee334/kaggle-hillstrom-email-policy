/-!
Source read at e13146f. This model follows `contact_count` in study.py:195-199.
The callers `budget_contrasts` (study.py:209-225) and `history_actions`
(study.py:246-256) pass the evaluation roster size. The first uses 10, 25,
50, 75 or 100 percent. The spending comparison uses 25 percent. Both inputs
are built-in Python integers. The theorem covers every pair of such integers.
Type checks for other Python values, ranking, ties and revenue estimates
are outside the model.

## Approximations

- exact `contactCount` study.py:195-199: Lean Int and Python int use arbitrary
  precision, and a rejected integer pair raises ValueError, represented by none.
- exact `contactCount` study.py:199: the divisor is positive, so integer
  division in both languages rounds the product down.
-/

namespace Budget

/-- study.py:195-199. The available number of contacts, or a rejected input. -/
def contactCount (n percent : Int) : Option Int :=
  if n < 0 ∨ percent < 0 ∨ 100 < percent then none
  else some (n * percent / 100)

def Capacity (n percent : Int) (result : Option Int) : Prop :=
  match result with
  | none => ¬ (0 ≤ n ∧ 0 ≤ percent ∧ percent ≤ 100)
  | some k =>
    0 ≤ n ∧ 0 ≤ percent ∧ percent ≤ 100 ∧ 0 ≤ k ∧ k ≤ n ∧
    100 * k ≤ n * percent ∧ n * percent < 100 * (k + 1)

instance (n percent : Int) (result : Option Int) : Decidable (Capacity n percent result) := by
  cases result <;> unfold Capacity <;> infer_instance

theorem capacity_exact (n percent : Int) : Capacity n percent (contactCount n percent) := by
  unfold contactCount
  split
  · simp only [Capacity]
    omega
  · have hn : 0 ≤ n := by omega
    have lower := Int.mul_nonneg hn (show 0 ≤ percent by omega)
    have upper := Int.mul_le_mul_of_nonneg_left (show percent ≤ 100 by omega) hn
    simp only [Capacity]
    omega

abbrev Input := Int × Int

def boundary : List Input :=
  let values := (List.range 103).map fun i => Int.ofNat i - 1
  values.flatMap fun n => values.map fun p => (n, p)

def badInputs : List Input :=
  boundary.filter fun (n, p) => !decide (Capacity n p (contactCount n p))

#eval badInputs
#guard badInputs.isEmpty
#guard boundary.any fun (n,p) => n == 0 && p == 0 && contactCount n p == some 0
#guard boundary.any fun (n,p) => n == 101 && p == 100 && contactCount n p == some n
#guard boundary.any fun (n,p) => n == 99 && p == 1 && contactCount n p == some 0
#guard boundary.any fun (n,p) => n == 1 && p == 101 && contactCount n p == none

def vectors : List Input :=
  [(-1,50), (0,0), (0,100), (1,-1), (1,0), (1,1), (1,99), (1,100), (1,101),
   (7,75), (9,10), (10,10), (11,10), (99,1), (100,1), (101,1),
   (32000,10), (32000,25), (32000,50), (32000,75), (32000,100),
   (2 ^ 63 + 1,99), (2 ^ 128 - 1,25), (2 ^ 256 + 1,100)]

/-- A fixed seed mixes small campaign sizes with signed inputs beyond machine width. -/
def generated : List Input := Id.run do
  let mut seed : Nat := 20261230
  let mut result : List Input := []
  for i in [:256] do
    seed := (48271 * seed) % 2147483647
    let raw : Int := Int.ofNat seed
    let n := if i % 2 == 0 then raw % 64001 else raw * 2 ^ (seed % 226)
    seed := (48271 * seed) % 2147483647
    let p := if i % 7 == 0 then Int.ofNat seed * 2 ^ (seed % 226)
             else Int.ofNat (seed % 103) - 1
    result := (if i % 5 == 0 then -n else n, if i % 14 == 0 then -p else p) :: result
  return result.reverse

def printVectors (inputs : List Input) : IO Unit := do
  for (n, p) in inputs do
    let expected := (contactCount n p).getD (-1)
    IO.println s!"{n},{p},{expected}"

#eval do
  IO.println s!"VECTORS {vectors.length} hand-picked, {generated.length} generated"
  printVectors vectors

end Budget
