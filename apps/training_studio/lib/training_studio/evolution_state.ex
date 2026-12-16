defmodule TrainingStudio.EvolutionState do
  @moduledoc "Bounded, server-supplied Evolution preview state; never authorizes compute."
  @page_size 50
  def page_size, do: @page_size

  def new do
    %{page: nil, selected: %{}, protocol: nil, ranking: nil, error: nil}
  end

  def page_offset(%{page: nil}, "refresh"), do: {:ok, 0}
  def page_offset(%{page: %{"offset" => offset}}, "refresh"), do: {:ok, offset}
  def page_offset(%{page: %{"offset" => offset}}, "previous") when offset > 0,
    do: {:ok, max(0, offset - @page_size)}
  def page_offset(%{page: %{"offset" => offset, "total" => total}}, "next")
      when offset + @page_size < total, do: {:ok, offset + @page_size}
  def page_offset(_, _), do: :error

  def load_page(offset, %{"version" => 1, "offset" => offset, "limit" => @page_size,
                          "total" => total, "checkpoints" => rows, "protocols" => protocols,
                          "promotion_authorized" => false, "submission_authorized" => false} = page)
      when is_integer(offset) and offset >= 0 and is_integer(total) and total >= 0
           and is_list(rows) and length(rows) <= @page_size and is_map(protocols) do
    if Enum.all?(rows, &valid_row?(&1, protocols)) and
         Enum.uniq_by(rows, & &1["id"]) == rows and
         Enum.all?(protocols, fn {id, spec} -> hex?(id) and is_map(spec) end) do
      %{new() | page: page}
    else
      page_error()
    end
  end
  def load_page(_, _), do: page_error()
  defp page_error, do: %{new() | error: "Inventario Evolution no disponible o inválido"}

  defp hex?(value), do: is_binary(value) and Regex.match?(~r/\A[a-f0-9]{64}\z/, value)
  defp digests?(values), do: is_list(values) and Enum.all?(values, &hex?/1)
  defp strings?(values), do: is_list(values) and Enum.all?(values, &is_binary/1)

  defp valid_row?(%{"id" => id, "roots" => roots, "descriptor" => d,
                    "approved_bundles" => bundles}, protocols)
      when is_map(d) and is_list(bundles) do
    hex?(id) and digests?(roots) and digests?(d["parents"]) and strings?(d["purposes"]) and
      is_integer(d["attempt"]) and is_integer(d["step"]) and
      is_binary(d["architecture"]) and is_binary(d["kind"]) and
      is_binary(d["operation"]) and is_binary(d["experiment"]) and
      Enum.all?(bundles, fn
        %{"digest" => digest, "protocol" => protocol, "target" => target} ->
          hex?(digest) and hex?(protocol) and Map.has_key?(protocols, protocol) and is_binary(target)
        _ -> false
      end)
  end
  defp valid_row?(_, _), do: false

  defp bundle_on_page(%{page: %{"checkpoints" => rows}}, id, digest) do
    with row when is_map(row) <- Enum.find(rows, &(&1["id"] == id)) do
      Enum.find(row["approved_bundles"], &(&1["digest"] == digest))
    end
  end
  defp bundle_on_page(_, _, _), do: nil

  def toggle(state, id, digest) do
    case bundle_on_page(state, id, digest) do
      %{"protocol" => protocol} ->
        cond do
          state.selected[id] == digest ->
            selected = Map.delete(state.selected, id)
            %{state | selected: selected, protocol: if(map_size(selected) == 0, do: nil, else: state.protocol),
              ranking: nil, error: nil}
          state.protocol != nil and state.protocol != protocol ->
            %{state | error: "Selecciona evidencias de un único protocolo"}
          true ->
            %{state | selected: Map.put(state.selected, id, digest), protocol: protocol,
              ranking: nil, error: nil}
        end
      _ ->
        %{state | error: "La evidencia no pertenece al inventario aprobado visible"}
    end
  end

  def clear_selection(state), do: %{state | selected: %{}, protocol: nil, ranking: nil, error: nil}

  def rank_payload(%{page: %{"protocols" => protocols}, selected: selected, protocol: id} = state)
      when map_size(selected) in 1..100 and is_binary(id) do
    if Map.has_key?(protocols, id) and
         Enum.all?(selected, fn {checkpoint, digest} ->
           match?(%{"protocol" => ^id}, bundle_on_page(state, checkpoint, digest))
         end) do
      {:ok, %{"protocol" => protocols[id], "selected_bundles" => selected}}
    else
      :error
    end
  end
  def rank_payload(_), do: :error

  def load_ranking(state, %{"version" => 1, "promotion_authorized" => false,
                           "submission_authorized" => false, "ranking" => ranking})
      when is_map(ranking) do
    with {:ok, _} <- rank_payload(state),
         %{"protocol" => protocol, "approved_bundles" => selected,
           "cohorts" => cohorts, "rejected" => rejected, "unevaluated" => unevaluated} <- ranking,
         true <- protocol == state.protocol and selected == state.selected,
         true <- is_list(cohorts) and Enum.all?(cohorts, &valid_cohort?/1),
         true <- is_map(rejected) and Enum.all?(rejected, fn {id, result} ->
           hex?(id) and is_map(result) and strings?(result["reasons"])
         end),
         true <- digests?(unevaluated) do
      %{state | ranking: ranking, error: nil}
    else
      _ -> rank_error(state)
    end
  end
  def load_ranking(state, _), do: rank_error(state)
  def rank_error(state), do: %{state | ranking: nil, error: "Ranking no disponible; actualiza las evidencias antes de repetir"}

  defp valid_cohort?(%{"cohort" => [architecture, parameters, config, tokenizer, tensors, roots, target, kind],
                       "profiles" => profiles, "champions" => champions, "pareto" => pareto,
                       "candidates" => candidates}) do
    is_binary(architecture) and is_integer(parameters) and hex?(config) and hex?(tokenizer) and
      hex?(tensors) and digests?(roots) and is_binary(target) and is_binary(kind) and
      is_map(profiles) and Enum.all?(profiles, fn
        {id, %{"scores" => scores, "cqs" => cqs}} ->
          hex?(id) and is_number(cqs) and is_map(scores) and
            Enum.all?(scores, fn {category, score} -> is_binary(category) and is_number(score) end)
        _ -> false
      end) and is_map(champions) and Enum.all?(champions, fn {category, id} ->
        is_binary(category) and Map.has_key?(profiles, id)
      end) and digests?(pareto) and Enum.all?(pareto, &Map.has_key?(profiles, &1)) and
      is_list(candidates) and Enum.all?(candidates, fn
        %{"parents" => parents, "methods" => methods, "status" => "metadata_candidate_only"} ->
          digests?(parents) and length(parents) == 2 and Enum.all?(parents, &Map.has_key?(profiles, &1)) and
            strings?(methods) and Enum.all?(methods, &(&1 in ["slerp", "ties", "dare"]))
        _ -> false
      end)
  end
  defp valid_cohort?(_), do: false

  # One physical read per tick: three metrics reads, then one inventory read.
  # Busy ticks do not advance this counter.
  def poll_operation(cycle) when cycle in 0..3 do
    {if(cycle == 3, do: :checkpoints, else: :metrics), rem(cycle + 1, 4)}
  end
end
