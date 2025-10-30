# CRITICAL TRADING SYSTEM REFACTORING: Data Integrity & Formal Verification Requirements

## ⚠️ SYSTEM CRITICALITY WARNING
This is a **CRITICAL TRADING SYSTEM** handling financial operations. ALL code MUST be:
- **Deterministic** - Same inputs ALWAYS produce same outputs
- **Verifiable** - Formal proof of correctness possible
- **Explicit** - NO implicit assumptions or fallbacks
- **Auditable** - Complete data lineage tracking

---

## 🔴 CRITICAL DATA INTEGRITY FAILURES

### **FAILURE #1: Index/Column Alignment Corruption**
**Impact**: HRP strategy produces WRONG portfolio weights - FINANCIAL LOSS RISK

#### Current State - UNACCEPTABLE:
```python
# BROKEN: Silent data corruption through type conversions
data_values = data_period.to_numpy()  # Loses ALL column information
returns.row(0)  # Positional access - NO column guarantee
np.array([weights_result.get(col, 0.0) for col in cols])  # Silent fallback to 0
```

#### Required State - FORMALLY VERIFIABLE:
```python
@dataclass(frozen=True)
class AssetData:
    """Immutable asset data with guaranteed column alignment"""
    assets: List[str]
    data: pl.DataFrame

    def __post_init__(self):
        assert self.data.columns == self.assets, f"Column mismatch: {self.data.columns} != {self.assets}"
        assert self.data.null_count().sum_horizontal()[0] == 0, "NULL values detected"

def calculate_returns(data: AssetData) -> AssetData:
    """Type-safe return calculation with column preservation"""
    returns_df = data.data.select([
        ((pl.col(asset).last() / pl.col(asset).first()) - 1).alias(asset)
        for asset in data.assets
    ])
    return AssetData(assets=data.assets, data=returns_df)
```

---

### **FAILURE #2: Silent Fallbacks Masking Errors**
**Impact**: System continues with WRONG data instead of failing

#### Current State - DANGEROUS:
```python
# BROKEN: Silent fallbacks hide critical errors
weights_result.get(col, 0.0)  # Silently assigns 0 weight if column missing
fillna(0)  # Replaces missing data with arbitrary value
try: ... except: ...  # Swallows exceptions without logging
if x is None: x = default  # Silent substitution
```

#### Required State - FAIL-FAST:
```python
def get_weight(weights: Dict[str, float], asset: str) -> float:
    """NO fallbacks - explicit failure on missing data"""
    if asset not in weights:
        raise ValueError(f"CRITICAL: No weight for asset {asset}")
    weight = weights[asset]
    if not (0 <= weight <= 1):
        raise ValueError(f"CRITICAL: Invalid weight {weight} for {asset}")
    return weight

# NO try/except without explicit error handling
def load_prices(path: str) -> pl.DataFrame:
    """Explicit error propagation"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"CRITICAL: Price file missing: {path}")

    df = pl.read_csv(path, strict=True)  # Fail on schema mismatch

    # Validate data integrity
    if df.null_count().sum_horizontal()[0] > 0:
        raise ValueError(f"CRITICAL: NULL values in price data")

    return df
```

---

## 🔴 AMBIGUOUS BRANCHING TO ELIMINATE

### **PATTERN #1: Optional Parameters Creating Multiple Code Paths**

#### Current - TOO MANY BRANCHES:
```python
if self.n_assets is not None and self.n_assets < len(data.columns):
    data = self._filter_top_assets(...)
elif self.selected_assets is not None:
    data = data[self.selected_assets]
# What if both are None? What if both are set?
```

#### Required - SINGLE CLEAR PATH:
```python
@dataclass(frozen=True)
class AssetSelection:
    """Explicit asset selection strategy"""
    strategy: Literal["ALL", "TOP_N", "SPECIFIC"]
    n_assets: Optional[int] = None
    asset_list: Optional[List[str]] = None

    def __post_init__(self):
        if self.strategy == "TOP_N":
            assert self.n_assets is not None and self.n_assets > 0
        elif self.strategy == "SPECIFIC":
            assert self.asset_list is not None and len(self.asset_list) > 0

def select_assets(data: pl.DataFrame, selection: AssetSelection) -> pl.DataFrame:
    """Single, deterministic selection path"""
    match selection.strategy:
        case "ALL":
            return data
        case "TOP_N":
            return select_top_n(data, selection.n_assets)
        case "SPECIFIC":
            return data.select(selection.asset_list)
        case _:
            raise ValueError(f"Invalid strategy: {selection.strategy}")
```

---

## 🔴 DATA CONSISTENCY VIOLATIONS TO FIX

### **VIOLATION #1: Mixed Type Systems (Polars/Pandas/NumPy)**

#### Current - TYPE CHAOS:
```python
# Data jumps between 3 different type systems!
polars_df = pl.read_csv(...)
pandas_df = polars_df.to_pandas()  # Type conversion 1
numpy_arr = pandas_df.values        # Type conversion 2
result = np.array(process(numpy_arr))  # Type conversion 3
```

#### Required - SINGLE TYPE SYSTEM:
```python
# ALL data stays in Polars with explicit schemas
@dataclass(frozen=True)
class TradingData:
    """Single source of truth for all trading data"""
    prices: pl.DataFrame
    returns: pl.DataFrame
    weights: pl.DataFrame

    def validate(self) -> None:
        """Enforce data contracts"""
        # All DataFrames must have same assets
        assert self.prices.columns == self.returns.columns == self.weights.columns
        # No nulls allowed
        assert self.prices.null_count().sum_horizontal()[0] == 0
        # Weights must sum to 1
        assert all(abs(self.weights.sum_horizontal()[i] - 1.0) < 1e-10
                  for i in range(len(self.weights)))
```

---

## 🔴 FORMAL VERIFICATION REQUIREMENTS

### **Requirement #1: Provable Correctness**

```python
from typing import NewType, Final
from dataclasses import dataclass

# Type definitions for compile-time checking
AssetName = NewType('AssetName', str)
Weight = NewType('Weight', float)  # Must be in [0, 1]
Return = NewType('Return', float)

@dataclass(frozen=True)
class PortfolioInvariant:
    """Invariants that MUST hold at all times"""
    WEIGHT_SUM: Final[float] = 1.0
    WEIGHT_MIN: Final[float] = 0.0
    WEIGHT_MAX: Final[float] = 1.0

    @staticmethod
    def verify_weights(weights: pl.Series) -> None:
        """Formal verification of weight constraints"""
        total = weights.sum()
        assert abs(total - 1.0) < 1e-10, f"Weights sum to {total}, not 1.0"
        assert weights.min() >= 0, f"Negative weight: {weights.min()}"
        assert weights.max() <= 1, f"Weight > 1: {weights.max()}"
```

### **Requirement #2: Deterministic Execution**

```python
import hashlib

class DeterministicOperation:
    """Base class ensuring deterministic execution"""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.operation_hash = None

    def execute(self, data: pl.DataFrame) -> pl.DataFrame:
        """Execute with determinism check"""
        # Hash input
        input_hash = hashlib.sha256(data.write_csv().encode()).hexdigest()

        # Execute operation
        result = self._execute_impl(data)

        # Hash output
        output_hash = hashlib.sha256(result.write_csv().encode()).hexdigest()

        # Store for audit
        self.operation_hash = (input_hash, output_hash)

        return result

    def _execute_impl(self, data: pl.DataFrame) -> pl.DataFrame:
        """Override with actual implementation"""
        raise NotImplementedError
```

---

## 🔴 IMMEDIATE ACTIONS - PRIORITY ORDER

### **Phase 1: STOP THE BLEEDING** (24 hours)
1. **REMOVE all `.to_numpy()` calls** - They destroy data integrity
2. **REMOVE all silent fallbacks** - Replace with explicit errors
3. **REMOVE all try/except blocks** without specific error handling
4. **ADD assertions** at every data transformation point

### **Phase 2: ESTABLISH TYPE SAFETY** (48 hours)
1. **CREATE frozen dataclasses** for all data structures
2. **IMPLEMENT type checking** with mypy strict mode
3. **ADD schema validation** for all DataFrames
4. **ENFORCE single type system** (Polars only)

### **Phase 3: FORMAL VERIFICATION** (1 week)
1. **WRITE property-based tests** for all operations
2. **IMPLEMENT invariant checking** at runtime
3. **ADD operation logging** with checksums
4. **CREATE audit trail** for all data transformations

---

## 🔴 FORBIDDEN PATTERNS - NEVER USE

```python
# NEVER: Silent fallbacks
x = dict.get(key, default)  # NO! Fail explicitly

# NEVER: Positional indexing
df.iloc[0]  # NO! Use column names
arr[0]      # NO! Use named access

# NEVER: Type conversions without validation
.to_numpy()   # NO! Stay in Polars
.to_pandas()  # NO! Stay in Polars

# NEVER: Implicit null handling
.fillna(0)         # NO! Investigate why nulls exist
.dropna()          # NO! Fix data source

# NEVER: Broad exception handling
try: ... except: pass  # NO! Handle specific errors

# NEVER: Optional parameters creating branches
if param is not None:  # NO! Use explicit strategies
```

---

## 🔴 TESTING REQUIREMENTS

### **Test #1: Column Alignment Verification**
```python
def test_column_alignment():
    """MUST PASS: Verify column order preserved"""
    assets = ['BTC', 'ETH', 'ADA']
    data = create_test_data(assets)

    # Process through entire pipeline
    result = pipeline(data)

    # Columns MUST match exactly
    assert result.columns == assets
    assert all(result['BTC'] == expected_btc)
```

### **Test #2: Determinism Verification**
```python
def test_determinism():
    """MUST PASS: Same input produces same output"""
    data = load_test_data()

    result1 = strategy.execute(data)
    result2 = strategy.execute(data)

    assert result1.equals(result2)
    assert hash(result1) == hash(result2)
```

---

## 🔴 SIGN-OFF REQUIREMENTS

Before ANY code goes to production:

- [ ] **NO silent fallbacks** - All errors explicit
- [ ] **NO type conversions** - Single type system (Polars)
- [ ] **NO positional indexing** - Named access only
- [ ] **NO null values** - Data validated at entry
- [ ] **NO ambiguous branches** - Single execution path
- [ ] **ALL assertions pass** - Runtime verification active
- [ ] **ALL tests pass** - 100% coverage required
- [ ] **Formal review completed** - Second developer sign-off

---

## SUMMARY

This trading system handles **REAL MONEY**. There is **ZERO tolerance** for:
- Data corruption
- Silent failures
- Ambiguous behavior
- Untested code

Every line of code must be:
- **Explicit** - No assumptions
- **Verifiable** - Provably correct
- **Deterministic** - Reproducible results
- **Auditable** - Complete trace

**FAILURE IS NOT AN OPTION - FAIL FAST, FAIL LOUD**