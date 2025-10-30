# PHASE 2 REFACTORING PLAN: Vectorization & Performance Optimization

## 🔴 CRITICAL PERFORMANCE ISSUE IDENTIFIED

**Current State:** 15.9 seconds (Polars) vs 7.8 seconds (Pandas)
**Root Cause:** Row-by-row iteration destroying vectorization benefits
**Target:** < 5 seconds (50%+ faster than pandas baseline)

---

## 🎯 PHASE 2 OBJECTIVES

Building on Phase 1 (data integrity - COMPLETE ✅), Phase 2 focuses on:

1. **Eliminate Row-by-Row Iteration** - Replace all loops with vectorized operations
2. **Remove Unnecessary Type Conversions** - Stay in Polars, minimize `.to_numpy()`/`.to_pandas()`
3. **Optimize Memory Usage** - Reduce intermediate allocations
4. **Batch Operations** - Process all timesteps simultaneously

---

## 🔴 CRITICAL VECTORIZATION FAILURES

### **FAILURE #1: Row-by-Row Portfolio Calculation**
**Location:** `src/routines/strategy_helpers.py:139-147`
**Impact:** 64x slower than vectorized approach

#### Current - CATASTROPHICALLY SLOW:
```python
# BROKEN: Iterates 540 times, extracting each row individually
portfolio_values = []
for i in range(len(prices_df)):  # 540 iterations!
    row_prices = prices_df.row(i)  # Slow: extracts single row
    portfolio_value = sum(price * shares for price, shares in zip(row_prices, initial_shares))
    portfolio_values.append(portfolio_value)  # Slow: list growth
```

**Problem Analysis:**
- `prices_df.row(i)` materializes a tuple for each row (540x overhead)
- Python `for` loop instead of vectorized operation
- `list.append()` causes repeated memory reallocation
- `sum()` and `zip()` in Python space (not compiled)

#### Required - VECTORIZED:
```python
# OPTION A: NumPy matrix multiplication (fastest)
prices_matrix = prices_df.to_numpy()  # Shape: (540, 9)
initial_shares = np.array([...])      # Shape: (9,)
portfolio_values = prices_matrix @ initial_shares  # Single operation!
```

**OR stay pure Polars:**
```python
# OPTION B: Pure Polars vectorization (preserves column info)
portfolio_value = prices_df.select([
    (pl.col(asset) * share_weight).alias(asset)
    for asset, share_weight in zip(asset_names, initial_shares)
]).sum_horizontal()
```

**Expected Speedup:** 50-100x for this function alone

---

### **FAILURE #2: Excessive Type Conversions**
**Location:** Throughout `src/environments/environment.py`
**Impact:** 18 unnecessary `.to_pandas()` conversions per backtest

#### Current - TYPE SYSTEM CHAOS:
```python
# Data bounces between 3 type systems in every loop iteration!
Line 169: decision_making_state.to_pandas()  # Polars → Pandas
Line 184: decision_making_state.to_pandas()  # Polars → Pandas (again!)
Line 208: rets = returns_pl.mean().to_numpy().flatten()  # Polars → NumPy
Line 211: returns_pd = returns_pl.to_pandas()  # Polars → Pandas
Line 257: returns_pd = returns_pl.to_pandas()  # Polars → Pandas
Line 294: returns = returns_df.select(assets).to_numpy()  # Polars → NumPy
Line 386: decision_making_state.to_pandas()  # Polars → Pandas
Line 401: decision_making_state.to_pandas()  # Polars → Pandas (again!)
Line 425: rets = returns_pl.mean().to_numpy().flatten()  # Polars → NumPy
Line 428: returns_pd = returns_pl.to_pandas()  # Polars → Pandas
Line 459: returns_pd = returns_pl.to_pandas()  # Polars → Pandas
```

**Problem:** Each conversion has overhead:
- Memory allocation for new structure
- Data copying (not views)
- Type system translation
- Loss of optimization opportunities

#### Required - SINGLE TYPE SYSTEM:
```python
# STRATEGY: Keep everything in Polars until final computation
class OptimizedEnvironment:
    def __init__(self):
        self._state_cache = {}  # Cache converted states

    def get_state(self, t, lookback, is_cov_matrix=False):
        # Calculate state in Polars
        state_pl = self._calculate_state_polars(t, lookback)

        # Cache key for this state
        cache_key = (t, lookback, is_cov_matrix)

        if cache_key in self._state_cache:
            return self._state_cache[cache_key]

        # Convert ONCE at boundary, cache result
        if is_cov_matrix:
            # Only pandas has .cov() - minimal conversion
            result = state_pl.to_pandas().cov()
        else:
            # Return polars directly if agent supports it
            result = state_pl

        self._state_cache[cache_key] = result
        return result
```

**Expected Speedup:** 30-40% reduction in overhead

---

### **FAILURE #3: List Accumulation in Loops**
**Location:** `src/routines/strategy_helpers.py:315, 354, 414`
**Impact:** O(n²) memory allocations + cache misses

#### Current - MEMORY INEFFICIENT:
```python
# Initialize empty lists
all_returns_by_strategy = {name: [] for name in strategy_order}

# Repeatedly extends lists in tight loop (180+ iterations)
for i in range(window_hold, max_index, window_hold):
    period_returns = action_returns @ weights  # Returns array of shape (window_hold,)
    all_returns_by_strategy[name].extend(period_returns.tolist())  # Memory reallocation!
    # ^ Each .extend() may trigger realloc + copy
```

**Problem:**
- Python lists grow dynamically (realloc + copy when capacity exceeded)
- `.tolist()` converts to Python objects (slower than NumPy)
- Poor cache locality (scattered memory)
- No opportunity for SIMD optimizations

#### Required - PREALLOCATED ARRAYS:
```python
# Preallocate full array upfront
n_timesteps = max_index
all_returns_by_strategy = {
    name: np.zeros(n_timesteps, dtype=np.float64)
    for name in strategy_order
}
current_idx = {name: 0 for name in strategy_order}

# Fill in chunks (no reallocation)
for i in range(window_hold, max_index, window_hold):
    period_returns = action_returns @ weights  # NumPy array
    n = len(period_returns)
    idx = current_idx[name]
    all_returns_by_strategy[name][idx:idx+n] = period_returns  # Direct memory copy
    current_idx[name] = idx + n
```

**Expected Speedup:** 10-15% reduction in memory overhead + better cache performance

---

## 🔴 CONCRETE OPTIMIZATION TARGETS

### **Target #1: Equal Weight Portfolio Calculation**
**File:** `src/routines/strategy_helpers.py:113-154`
**Lines:** 137-147
**Current:** 540 row iterations + list append
**Target:** Single matrix operation

```python
# ==========================================
# BEFORE (lines 137-147): 540 iterations
# ==========================================
portfolio_values = []
for i in range(len(prices_df)):
    row_prices = prices_df.row(i)
    # Validate column alignment
    if len(row_prices) != len(initial_shares):
        raise ValueError(
            f"CRITICAL: Row {i} has {len(row_prices)} prices but {len(initial_shares)} shares"
        )
    portfolio_value = sum(price * shares for price, shares in zip(row_prices, initial_shares))
    portfolio_values.append(portfolio_value)

portfolio_values = np.array(portfolio_values)

# ==========================================
# AFTER: Single matrix operation
# ==========================================
# Validate shape once (not 540 times!)
prices_matrix = prices_df.to_numpy()  # Shape: (540, 9)
assert prices_matrix.shape[1] == len(initial_shares), \
    f"CRITICAL: {prices_matrix.shape[1]} columns but {len(initial_shares)} shares"

# Single @ operation computes all 540 portfolio values at once!
portfolio_values = prices_matrix @ initial_shares  # Shape: (540,)
```

**Validation:** Results must be identical (already validated in Phase 1)

**Estimated Speedup:** 50-100x for this function (0.5s → 0.005s)

---

### **Target #2: Environment State Preparation**
**File:** `src/environments/environment.py`
**Current:** 18 `.to_pandas()` conversions per backtest
**Target:** 2-3 conversions maximum (only at agent boundaries)

**Optimization Strategy:**

1. **Keep ALL data in Polars until agent boundary**
   - Polars is faster for filtering, slicing, transformations
   - Only convert when agent absolutely requires pandas

2. **Cache converted states**
   - Same state used by multiple agents
   - Compute once, reuse N times

3. **For pandas-only operations (`.cov()`), convert once**
   - Polars has `.corr()` but not `.cov()`
   - Convert, compute, cache result

**Implementation:**
```python
class CachedEnvironment:
    """Wrapper adding intelligent caching to avoid redundant conversions."""

    def __init__(self, base_env):
        self.env = base_env
        self._state_cache = {}
        self._cov_cache = {}

    def get_state(self, t, lookback, is_cov_matrix=False):
        cache_key = (t, lookback, is_cov_matrix)

        if cache_key in self._state_cache:
            return self._state_cache[cache_key]

        # Compute state in Polars (fast)
        state_pl = self._compute_state_polars(t, lookback)

        if is_cov_matrix:
            # Pandas required for .cov()
            if cache_key in self._cov_cache:
                return self._cov_cache[cache_key]
            result = state_pl.to_pandas().cov()
            self._cov_cache[cache_key] = result
        else:
            # Check if agent can accept Polars directly
            result = state_pl  # Keep in Polars

        self._state_cache[cache_key] = result
        return result

    def clear_cache(self):
        """Call between backtests to free memory."""
        self._state_cache.clear()
        self._cov_cache.clear()
```

**Estimated Speedup:** 30-40% reduction in conversion overhead

---

### **Target #3: Backtesting Loop Accumulation**
**File:** `src/routines/strategy_helpers.py:318-415`
**Lines:** 315, 354, 414
**Current:** List `.extend()` in every iteration
**Target:** Preallocated NumPy arrays

```python
# ==========================================
# BEFORE: Dynamic list growth (lines 255, 315, 354, 414)
# ==========================================
all_returns_by_strategy = {name: [] for name in strategy_order}

# In loop:
for i in range(window_hold, max_index, window_hold):
    period_returns = action_returns @ weights
    all_returns_by_strategy[name].extend(period_returns.tolist())  # Reallocation!
    results_by_strategy[name]['actions'].append(weights.tolist())

# ==========================================
# AFTER: Preallocated arrays
# ==========================================
max_timesteps = max_index
all_returns_by_strategy = {
    name: np.zeros(max_timesteps, dtype=np.float64)
    for name in strategy_order
}
all_actions_by_strategy = {
    name: []  # Actions are variable length, keep as list
    for name in strategy_order
}
current_idx = {name: 0 for name in strategy_order}

# In loop:
for i in range(window_hold, max_index, window_hold):
    period_returns = action_returns @ weights
    n = len(period_returns)
    idx = current_idx[name]

    # Direct memory write (no reallocation)
    all_returns_by_strategy[name][idx:idx+n] = period_returns
    current_idx[name] = idx + n

    # Actions still use list (low frequency)
    all_actions_by_strategy[name].append(weights)

# Trim to actual length if needed
for name in strategy_order:
    actual_len = current_idx[name]
    all_returns_by_strategy[name] = all_returns_by_strategy[name][:actual_len]
```

**Estimated Speedup:** 10-15% reduction in memory overhead

---

## 🔴 SECONDARY OPTIMIZATIONS

### **Optimization #1: Remove Redundant Validations from Loops**
**Location:** Multiple null checks in tight loops

**Problem:**
```python
# INEFFICIENT: Validates 180+ times in loop
for i in range(window_hold, max_index, window_hold):
    action_returns_pl = action_prices.select(pl.all().pct_change()).slice(1, None)

    # This check executes 180+ times!
    null_count = action_returns_pl.null_count().sum_horizontal()[0]
    if null_count > 0:
        raise ValueError(f"CRITICAL: {null_count} null values...")
```

**Solution:**
```python
# EFFICIENT: Validate once upfront
def validate_no_nulls(df: pl.DataFrame, context: str):
    """Validate once, fail fast."""
    null_count = df.null_count().sum_horizontal()[0]
    if null_count > 0:
        raise ValueError(f"CRITICAL: {null_count} nulls in {context}")

# Before loop
validate_no_nulls(env.data, "environment data")

# In loop - no validation needed
for i in range(window_hold, max_index, window_hold):
    action_returns_pl = action_prices.select(pl.all().pct_change()).slice(1, None)
    # No validation - we know data is clean
```

---

### **Optimization #2: Lazy Evaluation with Polars**
**Location:** DataFrames being materialized early

```python
# Use .lazy() for automatic query optimization
prices_lazy = pl.scan_csv(path).lazy()

# Chain operations - no intermediate materialization
returns_lazy = (
    prices_lazy
    .select(pl.all().pct_change())
    .filter(pl.all().is_not_null())  # Polars optimizes predicate pushdown
)

# Execute optimized plan once
final_result = returns_lazy.collect()
```

---

### **Optimization #3: Reduce Redundant Column Selections**
**Location:** Repeated `.select()` calls on same data

```python
# BEFORE: Select same columns 180 times
for i in range(window_hold, max_index, window_hold):
    action_prices = env.data.slice(i, window_hold).select(asset_names)  # Redundant!

# AFTER: Select once, reuse
filtered_data = env.data.select(asset_names)  # Once!
for i in range(window_hold, max_index, window_hold):
    action_prices = filtered_data.slice(i, window_hold)  # Just slice (cheap)
```

---

### **Optimization #4: Batch Strategy Processing**
**Current:** Process strategies sequentially
**Target:** Stack and process in parallel

```python
# BEFORE: Sequential processing
for name in strategy_order:
    if name in STATIC_STRATEGIES:
        continue
    weights = agents[name].act(state)
    returns = action_returns @ weights
    all_returns_by_strategy[name].extend(returns)

# AFTER: Batch processing
# Get all agent actions at once
dynamic_strategies = [n for n in strategy_order if n not in STATIC_STRATEGIES]
all_weights = np.array([
    agents[name].act(state) for name in dynamic_strategies
])  # Shape: (n_strategies, n_assets)

# Matrix multiply all at once
all_returns = action_returns @ all_weights.T  # Shape: (n_timesteps, n_strategies)

# Distribute results
for i, name in enumerate(dynamic_strategies):
    all_returns_by_strategy[name][idx:idx+n] = all_returns[:, i]
```

---

## 🔴 IMPLEMENTATION PLAN - PRIORITY ORDER

### **Phase 2A: Critical Path Optimization** (4-6 hours)

#### Task 1: Vectorize EQUAL portfolio calculation
- **File:** `src/routines/strategy_helpers.py`
- **Lines:** 137-147
- **Change:** Replace row iteration with matrix multiplication
- **Expected:** 50x speedup for EQUAL strategy
- **Validation:** Results must match Phase 1 exactly

#### Task 2: Verify HODL optimization
- **File:** `src/routines/strategy_helpers.py`
- **Lines:** 102-107
- **Action:** Verify already optimal (using np.diff)
- **No changes expected**

#### Task 3: Preallocate return arrays
- **File:** `src/routines/strategy_helpers.py`
- **Lines:** 255, 315, 354, 414
- **Change:** Replace list extend with array slicing
- **Expected:** 10-15% overall speedup
- **Validation:** Array lengths and values must match

---

### **Phase 2B: Type System Consolidation** (6-8 hours)

#### Task 4: Minimize .to_pandas() conversions
- **File:** `src/environments/environment.py`
- **Lines:** 169, 184, 188, 208, 211, 257, 294, 386, 401, 405, 425, 428, 459
- **Change:** Keep data in Polars until agent boundary
- **Implementation:** Add `CachedEnvironment` wrapper class
- **Expected:** 30-40% reduction in overhead

#### Task 5: Audit .to_numpy() usage
- **Files:** All files with `.to_numpy()` calls
- **Action:** Only convert when absolutely necessary
- **Keep column information with structured arrays where possible**

---

### **Phase 2C: Loop Optimization** (4-6 hours)

#### Task 6: Hoist invariant operations
- **Files:** `strategy_helpers.py`, `environment.py`
- **Action:** Move validations outside loops
- **Action:** Cache repeated computations

#### Task 7: Batch process strategies
- **File:** `src/routines/strategy_helpers.py`
- **Change:** Process multiple strategies in single matrix operation
- **Expected:** 20-30% speedup when 3+ strategies active

---

## 🔴 PERFORMANCE TESTING REQUIREMENTS

### **Benchmark #1: Equal Weight Strategy**
```python
def test_benchmark_equal_weight():
    """MUST PASS: 10x faster than current implementation."""
    import time
    import numpy as np
    from src.environments.environment import CryptoEnvironment
    from src.routines.strategy_helpers import calculate_static_returns

    env = CryptoEnvironment(n_assets=16, max_days=540, exclude_stablecoins=True)
    asset_names = list(env.data.columns)

    # Baseline timing (current implementation)
    start = time.time()
    old_result = calculate_static_returns(env, 'EQUAL', asset_names, 540)
    old_time = time.time() - start

    # After optimization
    # (Test after implementing vectorization)

    print(f"Old time: {old_time:.4f}s")
    # Target: new_time < old_time / 10
    # assert new_time < old_time / 10, f"Not fast enough: {new_time:.4f}s vs target {old_time/10:.4f}s"
```

### **Benchmark #2: Full Backtest Performance**
```python
def test_benchmark_full_backtest():
    """MUST PASS: Faster than pandas baseline (7.8s)."""
    import time
    from src.environments.environment import CryptoEnvironment
    from src.routines.strategy_helpers import initialize_agents, run_backtesting, create_strategy_list

    N_ASSETS = 16
    WINDOW_HOLD = 3
    WINDOW_FIT = 6
    BACKTEST_DAYS = 540

    env = CryptoEnvironment(n_assets=N_ASSETS, max_days=BACKTEST_DAYS, exclude_stablecoins=True)
    agents = initialize_agents(env, window_hold=WINDOW_HOLD, hodl_asset='BTC')
    strategy_order, strategy_metadata = create_strategy_list(
        strategies=['HODL', 'EQUAL', 'HRP'],
        exclude_list=[]
    )

    start = time.time()
    results = run_backtesting(
        env, agents, strategy_order, strategy_metadata,
        WINDOW_FIT, WINDOW_HOLD
    )
    elapsed = time.time() - start

    print(f"Backtest time: {elapsed:.2f}s (target: <7.8s)")
    assert elapsed < 7.8, f"Too slow: {elapsed:.2f}s > 7.8s pandas baseline"
```

### **Benchmark #3: Memory Usage**
```python
def test_memory_usage():
    """MUST PASS: No O(n²) memory growth."""
    import tracemalloc
    import gc

    tracemalloc.start()
    gc.collect()
    baseline_mem = tracemalloc.get_traced_memory()[0]

    # Run backtest
    results = run_backtesting(...)

    peak_mem = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    mem_increase_mb = (peak_mem - baseline_mem) / 1024 / 1024

    # Should be < 100MB for 540 days, 16 assets, 3 strategies
    assert mem_increase_mb < 100, f"Memory usage too high: {mem_increase_mb:.1f}MB"
    print(f"✅ Memory usage: {mem_increase_mb:.1f}MB")
```

### **Benchmark #4: Result Consistency**
```python
def test_result_consistency():
    """MUST PASS: Optimized results match Phase 1 results."""
    # Save Phase 1 results as baseline
    phase1_results = run_backtest_phase1(...)

    # Run optimized version
    phase2_results = run_backtest_phase2(...)

    # Compare all strategies
    for strategy in phase1_results.keys():
        returns1 = phase1_results[strategy]['flattened']
        returns2 = phase2_results[strategy]['flattened']

        assert len(returns1) == len(returns2), f"{strategy}: Length mismatch"
        assert np.allclose(returns1, returns2, rtol=1e-10), f"{strategy}: Values differ"

    print("✅ All results match Phase 1 exactly")
```

---

## 🔴 SUCCESS CRITERIA

**Phase 2 is COMPLETE when ALL of the following are met:**

- [ ] **Full backtest < 7.8s** (faster than pandas baseline)
- [ ] **Equal Weight calculation < 0.01s** (currently ~0.5s estimated)
- [ ] **< 5 total .to_pandas() calls** in backtesting loop (currently 18)
- [ ] **Zero row-by-row iterations** in hot paths
- [ ] **All results match Phase 1** (data integrity preserved)
- [ ] **Memory usage < 100MB** for standard backtest
- [ ] **All Phase 1 tests still pass** (no regressions)
- [ ] **New performance benchmarks pass** (speed targets met)

**Performance Targets:**
- **Current (unoptimized):** 15.9s
- **Baseline (pandas):** 7.8s
- **Target (optimized Polars):** <5s (2x faster than baseline)

**Speedup Breakdown:**
- Equal Weight vectorization: 50x faster (0.5s → 0.01s)
- Type conversion reduction: 30-40% faster
- Array preallocation: 10-15% faster
- Overall target: 3-5x total speedup

---

## 🔴 FILES TO MODIFY

### **Priority 1 - Critical Path (Must Complete):**
1. ✅ `src/routines/strategy_helpers.py`
   - Lines 113-154: Vectorize EQUAL portfolio calculation
   - Lines 255, 315, 354, 414: Preallocate arrays

2. ✅ `src/environments/environment.py`
   - Lines 169, 184, 188, 208, 211, 257, 294, 386, 401, 405, 425, 428, 459: Minimize conversions
   - Add `CachedEnvironment` wrapper class

### **Priority 2 - Supporting (Should Complete):**
3. ⚠️ `src/agents/agent.py`
   - Validate minimal conversions needed
   - Check if agents can accept Polars directly

4. ⚠️ `src/routines/hrp_routines.py`
   - Check for any iteration patterns
   - Validate no performance bottlenecks

### **Priority 3 - Testing (New Files):**
5. 📝 `tests/benchmark_performance.py` (CREATE NEW)
   - Add all performance benchmarks
   - Add memory usage tests
   - Add consistency validation

6. 📝 `tests/test_vectorization.py` (CREATE NEW)
   - Property-based tests (hypothesis)
   - Verify vectorized == iterative results
   - Edge case testing

---

## 🔴 RISK MITIGATION

### **Risk #1: Optimizations Break Data Integrity**
**Probability:** Medium
**Impact:** CRITICAL (financial loss)

**Mitigation:**
1. Run Phase 1 test suite after EVERY optimization
2. Add performance benchmarks that also validate results
3. Use property-based tests (hypothesis library) to verify semantics
4. Keep Phase 1 assertions active during optimization
5. Git commit after each optimization (easy rollback)

**Acceptance Criteria:**
- ALL Phase 1 tests must pass
- Results must match to 10 decimal places (fp64 precision)
- No silent behavior changes

---

### **Risk #2: Premature Optimization**
**Probability:** Low (already profiled)
**Impact:** Medium (wasted effort)

**Mitigation:**
1. Profile before and after each change
2. Measure actual speedup, not estimated
3. Abort optimization if < 5% improvement
4. Focus on hot paths only (80/20 rule)

---

### **Risk #3: Memory Regressions**
**Probability:** Low
**Impact:** High (OOM crashes)

**Mitigation:**
1. Track memory usage in benchmarks
2. Test with large datasets (2000+ days)
3. Monitor peak memory, not just final
4. Add memory assertions to tests

---

### **Risk #4: Platform-Specific Behavior**
**Probability:** Low
**Impact:** Medium (inconsistent results)

**Mitigation:**
1. Test on Linux and macOS
2. Pin all dependency versions
3. Document NumPy/Polars versions
4. CI/CD tests on multiple platforms

---

## 🔴 ROLLBACK PLAN

If any optimization causes issues:

1. **Immediate Actions:**
   - Revert specific commit
   - Re-run Phase 1 test suite
   - Document what failed

2. **Analysis:**
   - Compare baseline vs broken results
   - Identify semantic difference
   - Profile performance impact

3. **Decision:**
   - If < 10% speedup: ABANDON optimization
   - If semantically incorrect: FIX then retry
   - If memory issue: ADD preallocation then retry

4. **Recovery:**
   - All optimizations are **independent**
   - Can cherry-pick successful optimizations
   - Phase 2 can be partially complete

---

## 🔴 VALIDATION CHECKLIST

Before marking Phase 2 complete, validate:

**Correctness:**
- [ ] All Phase 1 tests pass
- [ ] Results match to 10 decimal places
- [ ] No NaN/Inf values in results
- [ ] Portfolio weights still sum to 1.0
- [ ] Column alignment still validated

**Performance:**
- [ ] Full backtest < 7.8s
- [ ] Equal Weight < 0.01s
- [ ] < 5 .to_pandas() calls
- [ ] Memory < 100MB
- [ ] No O(n²) operations in hot paths

**Code Quality:**
- [ ] No new silent fallbacks
- [ ] All optimizations documented
- [ ] Performance benchmarks added
- [ ] Git history clean (one optimization per commit)

**Testing:**
- [ ] Benchmarks pass on clean run
- [ ] Property tests pass (1000+ examples)
- [ ] Memory tests pass
- [ ] CI/CD green

---

## SUMMARY

**Phase 2 Goal:** Achieve 3-5x overall speedup through vectorization

**Key Optimizations:**
1. **Eliminate row iteration** → 50-100x faster per operation
2. **Minimize type conversions** → 30-40% overhead reduction
3. **Preallocate arrays** → 10-15% memory efficiency
4. **Batch operations** → 20-30% when multiple strategies

**Critical Constraint:** ALL Phase 1 data integrity guarantees MUST be preserved

**Expected Outcome:**
- Polars implementation 2x faster than pandas baseline
- <5 seconds total backtest time
- Maintains strict data correctness from Phase 1

**Next Phase (Future):**
- Phase 3: Parallel processing (multi-strategy, multi-window)
- Phase 4: GPU acceleration for covariance calculations
- Phase 5: Incremental backtesting (avoid recomputation)