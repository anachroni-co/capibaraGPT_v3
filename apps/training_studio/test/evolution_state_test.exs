defmodule TrainingStudio.EvolutionStateTest do
  use ExUnit.Case, async: true
  alias TrainingStudio.EvolutionState, as: State

  defp id(char), do: String.duplicate(char, 64)
  defp spec, do: %{"version" => 1, "objectives" => %{"math" => %{"minimum" => 50, "weight" => 1}}}
  defp row(checkpoint, bundle, protocol) do
    %{"id" => checkpoint, "roots" => [checkpoint], "descriptor" => %{
      "attempt" => 1, "step" => 20, "architecture" => "capibara", "kind" => "full_state",
      "experiment" => String.duplicate("a", 32), "parents" => [], "purposes" => ["math"], "operation" => "train"},
      "approved_bundles" => [%{"digest" => bundle, "protocol" => protocol, "target" => "marenostrum5"}]}
  end
  defp page do
    %{"version" => 1, "offset" => 0, "limit" => 50, "total" => 51,
      "checkpoints" => [row(id("1"), id("a"), id("c")), row(id("2"), id("b"), id("d")),
                         row(id("3"), id("f"), id("c"))],
      "protocols" => %{id("c") => spec(), id("d") => Map.put(spec(), "version", 2)},
      "promotion_authorized" => false, "submission_authorized" => false}
  end
  defp loaded, do: State.load_page(0, page())
  defp selected, do: State.toggle(loaded(), id("1"), id("a"))
  defp result(state) do
    %{"version" => 1, "promotion_authorized" => false, "submission_authorized" => false,
      "ranking" => %{"protocol" => state.protocol, "approved_bundles" => state.selected,
                     "cohorts" => [%{"cohort" => ["capibara", 100, id("a"), id("b"),
                       id("c"), [id("1")], "marenostrum5", "full_state"],
                       "profiles" => %{id("1") => %{"scores" => %{"math" => 95}, "cqs" => 95}},
                       "champions" => %{"math" => id("1")}, "pareto" => [id("1")], "candidates" => []}],
                     "rejected" => %{}, "unevaluated" => [id("2")]}}
  end
  test "page contract and navigation are bounded" do
    state = loaded()
    assert state.error == nil
    assert {:ok, 0} = State.page_offset(state, "refresh")
    assert {:ok, 50} = State.page_offset(state, "next")
    assert :error = State.page_offset(state, "previous")
    assert :error = State.page_offset(state, "5000")
    assert %{page: nil, error: error} = State.load_page(50, page())
    assert is_binary(error)
  end
  test "invalid page and missing approved protocol fail closed" do
    assert %{page: nil} = State.load_page(0, Map.put(page(), "promotion_authorized", true))
    assert %{page: nil} = State.load_page(0, Map.put(page(), "protocols", %{}))
    assert %{page: nil} = State.load_page(0, Map.put(page(), "checkpoints", [%{}]))
  end
  test "only visible approved digest is selectable" do
    state = State.toggle(loaded(), id("1"), id("9"))
    assert state.selected == %{}
    assert state.error != nil
    state = State.toggle(loaded(), id("9"), id("a"))
    assert state.selected == %{}
    assert :error = State.rank_payload(state)
  end
  test "mixed protocols cannot be combined" do
    state = State.toggle(selected(), id("2"), id("b"))
    assert state.selected == %{id("1") => id("a")}
    assert state.error =~ "único protocolo"
  end
  test "rank payload contains only the server protocol and explicit evidence map" do
    state = State.toggle(selected(), id("3"), id("f"))
    assert {:ok, payload} = State.rank_payload(state)
    assert payload == %{"protocol" => spec(), "selected_bundles" => %{id("1") => id("a"), id("3") => id("f")}}
  end
  test "empty or forged selection cannot rank" do
    assert :error = State.rank_payload(loaded())
    forged = %{selected() | selected: %{id("1") => id("9")}}
    assert :error = State.rank_payload(forged)
  end
  test "toggle and clear invalidate a prior preview" do
    state = State.load_ranking(selected(), result(selected()))
    assert state.ranking != nil
    state = State.toggle(state, id("1"), id("a"))
    assert state.protocol == nil
    assert state.selected == %{}
    assert state.ranking == nil
    assert State.clear_selection(selected()).selected == %{}
  end
  test "rank response is scoped and never authorizes promotion" do
    state = selected()
    payload = result(state)
    assert State.load_ranking(state, payload).ranking == payload["ranking"]
    wrong = put_in(payload, ["ranking", "approved_bundles"], %{})
    assert State.load_ranking(state, wrong).ranking == nil
    assert State.load_ranking(state, Map.put(payload, "submission_authorized", true)).ranking == nil
    assert State.load_ranking(state, Map.put(payload, "promotion_authorized", true)).ranking == nil
  end
  test "invalid ranking structure and refresh are not stale results" do
    state = selected()
    invalid = put_in(result(state), ["ranking", "cohorts"], [%{}])
    assert State.load_ranking(state, invalid).ranking == nil
    assert State.load_page(0, page()).selected == %{}
    assert State.rank_error(State.load_ranking(state, result(state))).ranking == nil
  end
  test "one checkpoint read interleaved every four successful poll ticks" do
    {operations, cycle} = Enum.map_reduce(1..8, 0, fn _, c -> State.poll_operation(c) end)
    assert operations == [:metrics, :metrics, :metrics, :checkpoints, :metrics, :metrics, :metrics, :checkpoints]
    assert cycle == 0
  end
end
