import MarketPrice.KeyedRevision

set_option warningAsError true

namespace MarketPrice.NetLoad.KeyedLedger

open KeyedRevision

structure Batch where
  touched : UnitKey → Bool
  before : List SourceRow
  after : List SourceRow

def Batch.valid (batch : Batch) (rows : List SourceRow) : Prop :=
  (rows.filter fun row ↦ batch.touched row.1).Perm batch.before

def Batch.apply (batch : Batch) (rows : List SourceRow) : List SourceRow :=
  (rows.filter fun row ↦ !(batch.touched row.1)) ++ batch.after

structure Materialized where
  observedState : State
  unitRows : Int

def ofSource (slot : Key) (rows : List SourceRow) : Materialized :=
  let values := groupValues slot rows
  ⟨summary values, values.length⟩

def patchState (slot : Key) (current : Materialized) (batch : Batch) : Materialized :=
  let previous := groupValues slot batch.before
  let revised := groupValues slot batch.after
  ⟨delta current.observedState (summary previous) (summary revised),
    current.unitRows - (previous.length : Int) + (revised.length : Int)⟩

theorem patch_state_correct (slot : Key) (rows : List SourceRow) (batch : Batch)
    (h : batch.valid rows) :
    patchState slot (ofSource slot rows) batch = ofSource slot (batch.apply rows) := by
  have observations := batch_summary_correct rows batch.before batch.after batch.touched slot h
  have physical := batch_row_count_correct rows batch.before batch.after batch.touched slot h
  exact congr (congrArg Materialized.mk observations) physical

/-- Each element has a before-image proof against the state produced by the previous element. -/
inductive ValidLedger : List SourceRow → List SourceRow → Type
  | done (rows) : ValidLedger rows rows
  | advance (rows) (batch : Batch) (beforeImage : batch.valid rows) {final : List SourceRow}
      (tail : ValidLedger (batch.apply rows) final) : ValidLedger rows final

def run {first final : List SourceRow} (slot : Key) (state : Materialized) :
    ValidLedger first final → Materialized
  | .done _ => state
  | .advance _ batch _ tail => run slot (patchState slot state batch) tail

theorem ledger_correct {first final : List SourceRow} (slot : Key)
    (evidence : ValidLedger first final) :
    run slot (ofSource slot first) evidence = ofSource slot final := by
  induction evidence with
  | done => rfl
  | advance rows batch old tail ih =>
    simpa only [run, patch_state_correct slot rows batch old] using ih

#print axioms patch_state_correct
#print axioms ledger_correct

end MarketPrice.NetLoad.KeyedLedger
