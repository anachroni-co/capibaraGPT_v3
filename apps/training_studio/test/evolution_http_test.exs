defmodule TrainingStudioWeb.EvolutionHttpTest do
  use ExUnit.Case, async: false
  import Phoenix.ConnTest
  import Phoenix.LiveViewTest
  import Plug.Conn
  alias TrainingStudio.ApiClient
  @endpoint TrainingStudioWeb.Endpoint
  if System.get_env("CAPIBARA_CI_EVOLUTION_ONLY") != "1" do
    @moduletag :skip
  end

  test "real controller inventory, explicit ranking and interleaved checkpoint monitoring" do
    token = System.fetch_env!("TRAINING_API_TOKEN")
    password = System.fetch_env!("STUDIO_PASSWORD")
    base = System.fetch_env!("TRAINING_API_URL")
    assert {:ok, %{status: 401}} = Req.get(base <> "/evolution/checkpoints", retry: false)
    conn = build_conn() |> put_req_header("authorization", "Basic " <> Base.encode64("operator:" <> password))
    {:ok, view, html} = live(conn, "/")
    assert html =~ "Evolution Engine"
    refute html =~ token

    render_click(view, "evolution_page", %{"direction" => "refresh"})
    assert render_async(view, 5000) =~ "Checkpoints registrados: 3"
    assert render(view) =~ "Finalidad declarada: math"
    assert render(view) =~ "Sin evidencia aprobada activa"
    assert {:ok, %{"checkpoints" => rows}} = ApiClient.request(:get, "/evolution/checkpoints?limit=50&offset=0")
    selected = Enum.filter(rows, &(&1["approved_bundles"] != []))
    assert length(selected) == 2

    assert render_click(view, "evolution_toggle", %{"checkpoint" => String.duplicate("0", 64),
         "bundle" => hd(hd(selected)["approved_bundles"])["digest"]}) =~ "no pertenece al inventario"
    refute has_element?(view, "#evolution-ranking")

    Enum.each(selected, fn row ->
      bundle = hd(row["approved_bundles"])
      render_click(view, "evolution_toggle", %{"checkpoint" => row["id"], "bundle" => bundle["digest"]})
    end)
    render_click(view, "evolution_rank")
    ranked = render_async(view, 5000)
    assert ranked =~ "Campeones por categoría"
    assert ranked =~ "Frente de Pareto"
    assert ranked =~ "slerp, ties, dare"
    assert ranked =~ "98.00"
    assert ranked =~ "82.50"
    refute ranked =~ token
    assert render_click(view, "evolution_clear") =~ "Seleccionados para esta comparación: 0"
    refute has_element?(view, "#evolution-ranking")

    assert {:ok, [%{"id" => experiment}]} = ApiClient.request(:get, "/experiments")
    render_click(view, "select", %{"id" => experiment})
    render_click(view, "inspect", %{"kind" => "checkpoints"})
    assert render_async(view, 5000) =~ "Reconciliación Evolution"
    assert render(view) =~ "ya registrados: 3"
    render_click(view, "evolution_backfill")
    assert render_async(view, 5000) =~ "Estado: reconciled"

    # Drive the existing LiveView timer message without waiting a real minute.
    render_click(view, "polling")
    generation = :sys.get_state(view.pid).socket.assigns.poll_generation
    assert is_reference(generation)
    Enum.each(1..4, fn _ ->
      send(view.pid, {:monitor_tick, generation})
      render_async(view, 5000)
    end)
    assert :sys.get_state(view.pid).socket.assigns.poll_cycle == 0
    assert render(view) =~ "Reconciliación Evolution"
    render_click(view, "polling")
    refute :sys.get_state(view.pid).socket.assigns.polling
  end
end
