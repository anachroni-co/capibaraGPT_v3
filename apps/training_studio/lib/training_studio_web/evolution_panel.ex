defmodule TrainingStudioWeb.EvolutionPanel do
  use Phoenix.Component
  alias TrainingStudio.EvolutionState

  attr :state, :map, required: true
  attr :busy, :boolean, required: true
  def panel(assigns) do
    ~H"""
    <section id="evolution-engine">
      <h2>Evolution Engine</h2>
      <p>Inventario local y evaluación de evidencias aprobadas. No autoriza composición, envío ni promoción de modelos.</p>
      <button phx-click="evolution_page" phx-value-direction="refresh" disabled={@busy}>Consultar inventario Evolution</button>
      <p :if={@state.error} role="alert" class="error"><%= @state.error %></p>
      <div :if={@state.page}>
        <p>Checkpoints registrados: <%= @state.page["total"] %> · página desde <%= @state.page["offset"] + 1 %></p>
        <button phx-click="evolution_page" phx-value-direction="previous" disabled={@busy || EvolutionState.page_offset(@state, "previous") == :error}>Anterior</button>
        <button phx-click="evolution_page" phx-value-direction="next" disabled={@busy || EvolutionState.page_offset(@state, "next") == :error}>Siguiente</button>
        <p :if={@state.page["checkpoints"] == []}>No hay checkpoints en esta página.</p>
        <article :for={row <- @state.page["checkpoints"]} id={"evolution-checkpoint-" <> row["id"]}>
          <h3><%= row["descriptor"]["architecture"] %> · paso <%= row["descriptor"]["step"] %></h3>
          <p>Intento <%= row["descriptor"]["attempt"] %> · <%= row["descriptor"]["kind"] %> · <%= row["descriptor"]["operation"] %></p>
          <p>Finalidad declarada: <%= Enum.join(row["descriptor"]["purposes"], ", ") %></p>
          <details>
            <summary>Identidad y genealogía</summary>
            <p>Checkpoint: <code><%= row["id"] %></code></p>
            <p>Experimento: <code><%= row["descriptor"]["experiment"] %></code></p>
            <p>Padres: <%= if row["descriptor"]["parents"] == [], do: "Sin padres", else: Enum.join(row["descriptor"]["parents"], ", ") %></p>
            <p>Raíces: <%= Enum.join(row["roots"], ", ") %></p>
          </details>
          <p :if={row["approved_bundles"] == []}>Sin evidencia aprobada activa.</p>
          <div :for={bundle <- row["approved_bundles"]} class="evolution-evidence">
            <p><%= bundle["target"] %> · protocolo <code title={bundle["protocol"]}><%= short(bundle["protocol"]) %></code></p>
            <p>Evidencia <code title={bundle["digest"]}><%= short(bundle["digest"]) %></code></p>
            <button phx-click="evolution_toggle" phx-value-checkpoint={row["id"]} phx-value-bundle={bundle["digest"]}
                    aria-pressed={@state.selected[row["id"]] == bundle["digest"]}
                    disabled={@busy || (@state.protocol != nil && @state.protocol != bundle["protocol"])}>
              <%= if @state.selected[row["id"]] == bundle["digest"], do: "Quitar evidencia", else: "Seleccionar evidencia" %>
            </button>
          </div>
        </article>
        <p>Seleccionados para esta comparación: <%= map_size(@state.selected) %>. Cambiar o actualizar la página borra la selección.</p>
        <p :if={@state.protocol}>Protocolo seleccionado: <code><%= @state.protocol %></code></p>
        <details :if={@state.protocol}>
          <summary>Objetivos del protocolo</summary>
          <pre><%= Jason.encode!(@state.page["protocols"][@state.protocol], pretty: true) %></pre>
        </details>
        <button phx-click="evolution_clear" disabled={@busy || map_size(@state.selected) == 0}>Limpiar selección</button>
        <button phx-click="evolution_rank" disabled={@busy || EvolutionState.rank_payload(@state) == :error}>Calcular ranking de seleccionados</button>
      </div>
      <div :if={@state.ranking} id="evolution-ranking">
        <h3>Ranking de evidencias seleccionadas</h3>
        <p><%= map_size(@state.selected) %> evaluaciones seleccionadas · <%= length(@state.ranking["unevaluated"]) %> checkpoints no evaluados en esta comparación.</p>
        <p :if={@state.ranking["cohorts"] == []}>Ninguna evidencia elegible.</p>
        <article :for={cohort <- @state.ranking["cohorts"]} class="evolution-cohort">
          <h4><%= Enum.at(cohort["cohort"], 0) %> · <%= Enum.at(cohort["cohort"], 1) %> parámetros · <%= Enum.at(cohort["cohort"], 6) %> · <%= Enum.at(cohort["cohort"], 7) %></h4>
          <details><summary>Identidad de la cohorte</summary><pre><%= Jason.encode!(cohort["cohort"], pretty: true) %></pre></details>
          <div class="evolution-table">
            <table><thead><tr><th>Checkpoint</th><th>CQS</th><th>Perfil (0–100)</th></tr></thead>
              <tbody><tr :for={{id, profile} <- Enum.sort(cohort["profiles"])}>
                <td><code title={id}><%= short(id) %></code></td>
                <td><%= score(profile["cqs"]) %></td>
                <td><div :for={{category, value} <- Enum.sort(profile["scores"])}><%= category %>: <%= score(value) %></div></td>
              </tr></tbody>
            </table>
          </div>
          <h5>Campeones por categoría</h5>
          <ul><li :for={{category, id} <- Enum.sort(cohort["champions"])}><%= category %>: <code title={id}><%= short(id) %></code></li></ul>
          <h5>Frente de Pareto</h5>
          <ul><li :for={id <- cohort["pareto"]}><code title={id}><%= short(id) %></code></li></ul>
          <h5>Candidatos de composición (solo metadatos)</h5>
          <p :if={cohort["candidates"] == []}>No hay pares complementarios compatibles en esta selección.</p>
          <ul><li :for={candidate <- cohort["candidates"]}>
            <%= Enum.join(Enum.map(candidate["parents"], &short/1), " + ") %> · <%= Enum.join(candidate["methods"], ", ") %>
          </li></ul>
        </article>
        <h4 :if={map_size(@state.ranking["rejected"]) > 0}>Evidencias rechazadas</h4>
        <ul><li :for={{id, result} <- Enum.sort(@state.ranking["rejected"])}><code title={id}><%= short(id) %></code>: <%= Enum.join(result["reasons"], ", ") %></li></ul>
        <p>Resultados de esta consulta, no campeones globales ni autorización de uso. Actualiza y revalida antes de otra acción.</p>
      </div>
    </section>
    """
  end

  attr :summary, :any, required: true
  def observation(assigns) do
    ~H"""
    <div :if={is_map(@summary)} id="evolution-observation">
      <h4>Reconciliación Evolution</h4>
      <p>Estado: <%= @summary["status"] || "desconocido" %></p>
      <p :if={is_list(@summary["registered"])}>Registrados: <%= length(@summary["registered"]) %> · ya registrados: <%= length(@summary["existing"] || []) %> · solicitudes preparadas: <%= length(@summary["requests"] || []) %></p>
      <ul :if={is_list(@summary["pending"])}><li :for={item <- @summary["pending"]}>Intento <%= item["attempt"] %> · paso <%= item["step"] %>: <%= item["reason"] %></li></ul>
      <p :if={is_list(@summary["unavailable_attempts"]) && @summary["unavailable_attempts"] != []}>Intentos sin inventario: <%= Enum.join(@summary["unavailable_attempts"], ", ") %></p>
      <p>Sin envío ni promoción autorizados.</p>
    </div>
    """
  end

  defp short(value), do: String.slice(value, 0, 12)
  defp score(value), do: :erlang.float_to_binary(value * 1.0, decimals: 2)
end
