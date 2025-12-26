import re
import uuid
from typing import Dict, List, Optional, Any, Tuple
import tenacity
import requests

from loguru import logger

from kimina_prover_rl.reward.proof_utils import get_problem_name
from concurrent.futures import ThreadPoolExecutor, as_completed


class Lean4Client:
    def __init__(self, url: str, api_key: Optional[str] = None, timeout: int = 300):
        self.url = url
        self.api_key = api_key
        self.timeout = timeout

    def one_pass_verify(self, code: str, infotree_type: Optional[str] = None) -> Dict[str, Any]:
        codes = [{"code": code, "custom_id": str(uuid.uuid4())}]
        json_data = {
            "method": "one_pass_verify_batch",
            "codes": codes,
            "timeout": self.timeout,
            "infotree_type": infotree_type,
        }
        response = self._query(json_data)
        if "results" in response:
            assert len(response["results"]) == 1
            response = response["results"][0]
        return response

    def _query(
        self,
        json_data: Dict[str, Any],
        n_retries: int = 10,
        url: Optional[str] = None,
    ) -> Dict[str, Any]:
        @tenacity.retry(
            stop = tenacity.stop_after_attempt(n_retries),
            wait = tenacity.wait_exponential(multiplier=1, min=1, max=10),
            before_sleep=lambda state: logger.exception(state.outcome.exception()),
        )
        def query_with_retries(url):
            headers = {
                "Content-Type" : "application/json",
                "Accept" : "application/json",
                "Authorization" : f"Bearer {self.api_key}",
            }
            method = json_data["method"]

            # if self.all_address is None or len(self.all_address) == 0:
            #     logger.info("No address, refresh all address")
            #     self.refresh_all_address()

            # # random select an address
            # url = random.choice(self.all_address)

            url = self.url
            response = requests.post(
                f"{url}/{method}",
                headers=headers,
                json=json_data,
            )
            res = response.json()

            return res
    
        return query_with_retries(url)

def extract_depend_axioms(data: Dict[str, Any], theorem_name: str) -> List[str]:
    """
    Extract dependent axioms from Lean4 feedback data for a specific theorem.

    Args:
        data: The feedback data from Lean4 client.
        theorem_name: The name of the theorem to extract axioms for.

    Returns:
        List of dependent axioms for the theorem.
    """
    if not isinstance(data, dict) or not theorem_name or not theorem_name.strip():
        logger.warning(f"Invalid input to extract_depend_axioms: data type={type(data)}, theorem_name={theorem_name}")
        return []

    result = []
    target = f"'{theorem_name}' depends on axioms:"
    target1 = f"'{theorem_name}' does not depend on any axioms"

    def recurse(x: Any) -> None:
        if isinstance(x, dict):
            for v in x.values():
                recurse(v)
        elif isinstance(x, list):
            for v in x:
                recurse(v)
        elif isinstance(x, str) and target in x:
            # Find all bracketed content that might contain axioms
            matches = re.findall(r"\[(.*?)\]", x)
            if matches:
                result.extend(matches)
        elif isinstance(x, str) and target1 in x:
            result.append("rfl")

    recurse(data)

    if not result:
        logger.debug(f"No axioms found for theorem '{theorem_name}'")
        return []

    # Process all found matches and extract individual axioms
    axioms = []
    for match in result:
        # Split by comma and clean up whitespace, no deduplication needed
        axioms.extend([x.strip() for x in match.split(",") if x.strip()])

    # logger.debug(f"Found {len(axioms)} axioms for theorem '{theorem_name}': {axioms}")
    return axioms

def verify(
    code: str,
    lean4_client: Lean4Client,
    accept_sorry: bool = False,
    infotree_type: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Verify a Lean4 theorem and check its axioms.

    Args:
        code: The Lean4 code to verify.
        theorem_name: The name of the theorem in the code.
        lean4_client: The Lean4 client instance.
        accept_sorry: Whether to accept theorems that use 'sorry'.
        infotree_type: Optional infotree type for verification.

    Returns:
        Tuple of (is_valid, verification_result).
    """
    # Input validation
    if not code or not code.strip():
        logger.error("Empty or invalid code provided for verification")
        return False, {}


    try:
        # logger.info(f"Verifying theorem '{theorem_name}' with accept_sorry={accept_sorry}")
        theorem_name = get_problem_name(code)
        code = code + f"\n\n#print axioms {theorem_name}"
        # Perform verification
        res = lean4_client.one_pass_verify(code, infotree_type)

        if not res:
            logger.error("Empty verification result from Lean4 client")
            return False, {}

        # Extract axioms
        result = extract_depend_axioms(res, theorem_name)

        # logger.debug(f"Theorem '{theorem_name}' axioms: {result}")

        if result == ["rfl"]:
            return True, res

        # Check axioms based on accept_sorry setting
        if accept_sorry:
            expected_axioms = {'propext', 'sorryAx', 'Classical.choice', 'Quot.sound'}
        else:
            expected_axioms = {'propext', 'Classical.choice', 'Quot.sound'}

        actual_axioms = set(result)
        is_valid = actual_axioms.issubset(expected_axioms)

        # logger.info(f"Theorem '{theorem_name}' verification result: {is_valid} (axioms: {actual_axioms})")

        if not result:
            logger.warning(f"No axioms found for theorem '{theorem_name}'")
            return False, res

        return is_valid, res

    except Exception as e:
        logger.error(f"Error when verifying theorem '{theorem_name}': {e}")
        return False, {}

def verify_concurrent(
    codes: List[str],
    lean4_client: Lean4Client,
    accept_sorry: bool = False,
    infotree_type: Optional[str] = None,
    max_workers: int = 8,
) -> List[Tuple[bool, Dict[str, Any]]]:
    """
    并发验证多个 Lean4 定理代码。

    按输入顺序返回结果列表，每个元素与 `verify` 的返回一致。
    """
    if not isinstance(codes, list) or len(codes) == 0:
        return []

    results: List[Tuple[bool, Dict[str, Any]]] = [ (False, {}) for _ in range(len(codes)) ]

    def _task(idx: int, code: str) -> Tuple[int, Tuple[bool, Dict[str, Any]]]:
        ok, res = verify(
            code=code,
            lean4_client=lean4_client,
            accept_sorry=accept_sorry,
            infotree_type=infotree_type,
        )
        return idx, (ok, res)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = { executor.submit(_task, i, c): i for i, c in enumerate(codes) }
        for fut in as_completed(futures):
            idx, value = fut.result()
            results[idx] = value

    return results

if __name__ == "__main__":
    client = Lean4Client(url = 'http://localhost:8000')
    # code = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n\ntheorem amc12_2001_p5 :\n    Finset.prod (Finset.filter (fun x => ¬Even x) (Finset.range 10000)) (id : ℕ → ℕ) =\n      10000! / (2 ^ 5000 * 5000!) := by \n  native_decide"
    # code = "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n\ntheorem aime_1991_p9 (x : ℝ) (m : ℚ) (h₀ : 1 / Real.cos x + Real.tan x = 22 / 7)\n    (h₁ : 1 / Real.sin x + 1 / Real.tan x = m) : ↑m.den + m.num = 44 := by\n  have h2 : Real.cos x ≠ 0 := by\n    by_contra h\n    have htan : Real.tan x = 0 := by\n      rw [Real.tan_eq_sin_div_cos]\n      simp [h]\n    rw [htan, h] at h₀\n    norm_num at h₀\n  have h3 : Real.sin x ≠ 0 := by\n    by_contra h\n    have htan : Real.tan x = 0 := by\n      rw [Real.tan_eq_sin_div_cos]\n      simp [h]\n    rw [htan] at h₀\n    field_simp [h2] at h₀\n    all_goals\n      nlinarith [Real.sin_sq_add_cos_sq x, h]\n  have eq1 : 1 / Real.cos x + Real.tan x = (1 + Real.sin x) / Real.cos x := by\n    have htan : Real.tan x = Real.sin x / Real.cos x := by\n      rw [Real.tan_eq_sin_div_cos]\n    rw [htan]\n    have h4 : Real.cos x ≠ 0 := h2\n    field_simp [h4]\n  rw [eq1] at h₀\n  have eq2 : 7 * (1 + Real.sin x) = 22 * Real.cos x := by\n    have h4 : Real.cos x ≠ 0 := h2\n    field_simp at h₀ ⊢\n    nlinarith [Real.sin_sq_add_cos_sq x]\n  have eq3 : Real.sin x ^ 2 + Real.cos x ^ 2 = 1 := Real.sin_sq_add_cos_sq x\n  have h4 : Real.sin x = 435 / 533 := by\n    have h5 : (Real.sin x - 435 / 533) * (Real.sin x + 1) = 0 := by\n      nlinarith [eq2, eq3]\n    cases' (mul_eq_zero.mp h5) with h6 h7\n    · -- case $\\sin x = 435/533$\n      linarith\n    · -- case $\\sin x = -1$\n      have h9 : Real.sin x = -1 := by linarith\n      have h10 : Real.cos x = 0 := by\n        rw [h9] at eq2\n        nlinarith\n      contradiction\n  have eq4 : Real.cos x = 3388 / 5863 := by\n    rw [show Real.sin x = 435 / 533 by linarith [h4]] at eq2\n    nlinarith [Real.sin_sq_add_cos_sq x, h2]\n  have eq5 : (1 / Real.sin x + 1 / Real.tan x : ℝ) = (29 / 15 : ℚ) := by\n    have htan : Real.tan x = Real.sin x / Real.cos x := by\n      rw [Real.tan_eq_sin_div_cos]\n    rw [htan]\n    have h7 : Real.sin x ≠ 0 := h3\n    have h8 : Real.cos x ≠ 0 := h2\n    have eq6 : (1 / Real.sin x + 1 / (Real.sin x / Real.cos x) : ℝ) = (1 + Real.cos x) / Real.sin x := by\n      field_simp [h7, h8]\n      all_goals nlinarith\n    rw [eq6]\n    rw [show Real.sin x = (435 / 533 : ℝ) by linarith [h4], \n        show Real.cos x = (3388 / 5863 : ℝ) by linarith [eq4]]\n    norm_num\n  have hm : m = (29 / 15 : ℚ) := by\n    have h9 : (m : ℝ) = (29 / 15 : ℚ) := by\n      linarith [h₁, eq5]\n    exact_mod_cast h9\n  rw [hm]\n  norm_num"
    # code ="import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n\ntheorem algebra_apbon2pownleqapownpbpowon2 (a b : ℝ) (n : ℕ) (h₀ : 0 < a ∧ 0 < b) (h₁ : 0 < n) :\n    ((a + b) / 2) ^ n ≤ (a ^ n + b ^ n) / 2 := by\n  rcases h₀ with ⟨ha, hb⟩\n  have h2 : ∀ (n : ℕ), ((a + b) / 2) ^ n ≤ (a ^ n + b ^ n) / 2 := by\n    intro n\n    induction n with\n    | zero =>\n      norm_num\n    | succ k ih =>\n      have h3 : ((a + b) / 2 : ℝ) ^ (k + 1 : ℕ) = ((a + b) / 2) * ((a + b) / 2) ^ k := by\n        ring_nf\n      rw [h3]\n      have h4 : ((a + b) / 2 : ℝ) ^ k ≤ (a ^ k + b ^ k) / 2 := by\n        apply ih\n      have h5 : ((a + b) / 2 : ℝ) * ((a + b) / 2 : ℝ) ^ k ≤ ((a + b) / 2 : ℝ) * ((a ^ k + b ^ k) / 2) := by\n        apply mul_le_mul_of_nonneg_left\n        linarith\n        have h6 : 0 ≤ (a + b) / 2 := by\n          nlinarith\n        all_goals nlinarith\n      have h7 : ((a + b) / 2 : ℝ) * ((a ^ k + b ^ k) / 2) ≤ (a ^ (k + 1 : ℕ) + b ^ (k + 1 : ℕ)) / 2 := by\n        have h8 : (a + b) * (a ^ k + b ^ k) ≤ 2 * (a ^ (k + 1 : ℕ) + b ^ (k + 1 : ℕ)) := by\n          have h9 : a ^ (k + 1 : ℕ) = a * a ^ k := by\n            ring_nf\n          have h10 : b ^ (k + 1 : ℕ) = b * b ^ k := by\n            ring_nf\n          rw [h9, h10]\n          have h11 : a * b ^ k + b * a ^ k ≤ a * a ^ k + b * b ^ k := by\n            have h19 : (a - b) * (a ^ k - b ^ k) ≥ 0 := by\n              by_cases h20 : a ≥ b\n              · -- If a ≥ b, then a - b ≥ 0 and a^k ≥ b^k\n                have h21 : a - b ≥ 0 := by linarith\n                have h22 : a ^ k ≥ b ^ k := by\n                  apply pow_le_pow_left\n                  all_goals nlinarith\n                have h23 : (a - b) * (a ^ k - b ^ k) ≥ 0 := by\n                  apply mul_nonneg\n                  · linarith\n                  · nlinarith\n                linarith\n              · -- If a < b, then a - b ≤ 0 and a^k ≤ b^k\n                have h24 : a < b := by linarith\n                have h25 : a - b ≤ 0 := by linarith\n                have h26 : a ^ k ≤ b ^ k := by\n                  apply pow_le_pow_left\n                  all_goals nlinarith\n                have h27 : (a - b) * (a ^ k - b ^ k) ≥ 0 := by\n                  nlinarith\n                linarith\n            nlinarith [mul_pos ha hb, sq_nonneg (a ^ k - b ^ k), sq_nonneg (a - b)]\n          nlinarith\n        have h16 : ((a + b) / 2 : ℝ) * ((a ^ k + b ^ k) / 2) = ( (a + b) * (a ^ k + b ^ k) ) / 4 := by\n          ring_nf\n        rw [h16]\n        have h18 : ( (a + b) * (a ^ k + b ^ k) ) / 4 ≤ (a ^ (k + 1 : ℕ) + b ^ (k + 1 : ℕ) ) / 2 := by\n          nlinarith\n        linarith\n      have h8 : ((a + b) / 2 : ℝ) * ((a + b) / 2 : ℝ) ^ k ≤ (a ^ (k + 1 : ℕ) + b ^ (k + 1 : ℕ)) / 2 := by\n        nlinarith\n      simpa using h8\n  specialize h2 n\n  simpa using h2"
    a = {"id": "c591", "nl_problem": "What is $\\log_{7}{2400}$ rounded to the nearest integer?", "formal_statement": "theorem c591 : round (Real.logb 7 2400) = 4 :=", "formal_code": "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat Classical Polynomial\n\ntheorem c591 : round (Real.logb 7 2400) = 4 := by\n  -- First prove that 7^7 < 2400^2 to establish the base inequality\n  have h₀ : (7 : ℝ) ^ 7 < (2400 : ℝ) ^ 2 := by\n    norm_num\n    <;>\n    linarith [pow_pos (by norm_num : (0 : ℝ) < 7) 7]\n  \n  -- Use the logarithm inequality: if a < b then log a < log b for a,b > 0\n  have h₁ : (7 : ℝ) * Real.log 7 < 2 * Real.log 2400 := by\n    have h₁₀ : Real.log ((7 : ℝ) ^ 7) < Real.log ((2400 : ℝ) ^ 2) := by\n      apply Real.log_lt_log (by positivity)\n      exact h₀\n    have h₁₁ : Real.log ((7 : ℝ) ^ 7) = (7 : ℝ) * Real.log 7 := by\n      rw [Real.log_pow]\n      <;> norm_num\n      <;> ring\n      <;> field_simp\n      <;> ring\n    have h₁₂ : Real.log ((2400 : ℝ) ^ 2) = 2 * Real.log 2400 := by\n      rw [Real.log_pow]\n      <;> norm_num\n      <;> ring\n      <;> field_simp\n      <;> ring\n    rw [h₁₁, h₁₂] at h₁₀\n    linarith\n  \n  -- Transform the inequality to isolate log 2400\n  have h₂ : (7 / 2 : ℝ) * Real.log 7 < Real.log 2400 := by\n    have h₂₁ : (7 / 2 : ℝ) * Real.log 7 < Real.log 2400 := by\n      -- Divide both sides of h₁ by 2 to get the desired inequality\n      have h₂₂ : 0 < Real.log 7 := Real.log_pos (by norm_num)\n      have h₂₃ : 0 < (2 : ℝ) := by norm_num\n      nlinarith\n    exact h₂₁\n  \n  -- Prove the lower bound for logb 7 2400 using the definition of logarithm base\n  have h₃ : Real.logb 7 2400 > (7 / 2 : ℝ) := by\n    have h₃₁ : Real.logb 7 2400 = Real.log 2400 / Real.log 7 := by\n      rw [Real.logb]\n      <;> field_simp\n    rw [h₃₁]\n    have h₃₂ : 0 < Real.log 7 := Real.log_pos (by norm_num)\n    have h₃₃ : (7 / 2 : ℝ) * Real.log 7 < Real.log 2400 := h₂\n    have h₃₄ : (7 / 2 : ℝ) < Real.log 2400 / Real.log 7 := by\n      -- Prove that 7/2 < log 2400 / log 7 using the given inequality\n      have h₃₅ : 0 < Real.log 7 := Real.log_pos (by norm_num)\n      have h₃₆ : (7 / 2 : ℝ) * Real.log 7 < Real.log 2400 := h₂\n      have h₃₇ : (7 / 2 : ℝ) < Real.log 2400 / Real.log 7 := by\n        -- Use the fact that log 7 is positive to divide both sides by log 7\n        rw [lt_div_iff h₃₅]\n        nlinarith\n      exact h₃₇\n    linarith\n  \n  -- Prove that 7^4 > 2400 to establish the upper bound inequality\n  have h₄ : (7 : ℝ) ^ 4 > (2400 : ℝ) := by\n    norm_num\n    <;>\n    linarith [pow_pos (by norm_num : (0 : ℝ) < 7) 4]\n  \n  -- Use the logarithm inequality in the other direction: if a > b then log a > log b\n  have h₅ : Real.log 2400 < (4 : ℝ) * Real.log 7 := by\n    have h₅₁ : Real.log ((7 : ℝ) ^ 4) > Real.log (2400 : ℝ) := by\n      apply Real.log_lt_log (by positivity)\n      <;> norm_num at h₄ ⊢ <;> linarith\n    have h₅₂ : Real.log ((7 : ℝ) ^ 4) = (4 : ℝ) * Real.log 7 := by\n      rw [Real.log_pow]\n      <;> norm_num\n      <;> ring\n      <;> field_simp\n      <;> ring\n    linarith\n  \n  -- Prove the upper bound for logb 7 2400\n  have h₆ : Real.logb 7 2400 < (4 : ℝ) := by\n    have h₆₁ : Real.logb 7 2400 = Real.log 2400 / Real.log 7 := by\n      rw [Real.logb]\n      <;> field_simp\n    rw [h₆₁]\n    have h₆₂ : 0 < Real.log 7 := Real.log_pos (by norm_num)\n    have h₆₃ : Real.log 2400 < (4 : ℝ) * Real.log 7 := h₅\n    have h₆₄ : Real.log 2400 / Real.log 7 < (4 : ℝ) := by\n      rw [div_lt_iff h₆₂]\n      nlinarith\n    linarith\n  \n  -- Final step: prove that round(logb 7 2400) = 4 using the bounds we established\n  have h₇ : round (Real.logb 7 2400) = 4 := by\n    have h₇₁ : Real.logb 7 2400 > (7 / 2 : ℝ) := h₃\n    have h₇₂ : Real.logb 7 2400 < (4 : ℝ) := h₆\n    have h₇₃ : round (Real.logb 7 2400) = 4 := by\n      -- Use the properties of the round function to prove the statement\n      have h₇₄ : (4 : ℝ) - 1 / 2 < Real.logb 7 2400 := by\n        norm_num at h₇₁ ⊢\n        <;> linarith\n      have h₇₅ : Real.logb 7 2400 < (4 : ℝ) + 1 / 2 := by\n        norm_num at h₇₂ ⊢\n        <;> linarith\n      -- Use the properties of the round function to prove the statement\n      have h₇₆ : round (Real.logb 7 2400) = 4 := by\n        rw [round_eq]\n        -- Use the properties of the floor function to prove the statement\n        have h₇₇ : ⌊(Real.logb 7 2400 + 1 / 2 : ℝ)⌋ = 4 := by\n          rw [Int.floor_eq_iff]\n          constructor\n          · -- Prove the lower bound: 4 ≤ logb 7 2400 + 1/2\n            norm_num at h₇₄ ⊢\n            <;>\n            (try norm_num) <;>\n            (try linarith) <;>\n            (try\n              {\n                norm_num at h₇₁ h₇₂ ⊢\n                <;>\n                (try linarith)\n              })\n          · -- Prove the upper bound: logb 7 2400 + 1/2 < 5\n            norm_num at h₇₅ ⊢\n            <;>\n            (try norm_num) <;>\n            (try linarith) <;>\n            (try\n              {\n                norm_num at h₇₁ h₇₂ ⊢\n                <;>\n                (try linarith)\n              })\n        rw [h₇₇]\n        <;> norm_num\n      exact h₇₆\n    exact h₇₃\n  \n  rw [h₇]\n  <;> norm_num", "formal_type": "Lean", "header": "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat Classical Polynomial\n\n", "message": "[{\"data\": \"unknown identifier 'lt_div_iff'\", \"endPos\": {\"column\": 22, \"line\": 55}, \"pos\": {\"column\": 12, \"line\": 55}, \"severity\": \"error\"}, {\"data\": \"unknown identifier 'div_lt_iff'\", \"endPos\": {\"column\": 20, \"line\": 88}, \"pos\": {\"column\": 10, \"line\": 88}, \"severity\": \"error\"}, {\"error\": \"lean code语法校验不通过\"}]"}

    # code ="import Mathlib\nopen BigOperators Real Nat Topology Rat\n\n\ntheorem algebra_apbon2pownleqapownpbpowon2 : 1 + 1 = 2 := by\n  rfl"
    print(verify(code = a["formal_code"], lean4_client = client))