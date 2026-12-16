defmodule TrainingStudioWeb.HttpIntegrationTest do
  use ExUnit.Case, async: false
  import Phoenix.ConnTest
  import Phoenix.LiveViewTest
  import Plug.Conn
  @endpoint TrainingStudioWeb.Endpoint
  if System.get_env("CAPIBARA_CI_SIMULATED") != "1" do
    @moduletag :skip
  end

  test "operator creates, submits, monitors and cancels through real HTTP" do
    token = System.fetch_env!("TRAINING_API_TOKEN")
    password = System.fetch_env!("STUDIO_PASSWORD")
    base = System.fetch_env!("TRAINING_API_URL")
    assert {:ok, %{status: 401}} = Req.get(base <> "/clusters", retry: false)
    conn = build_conn() |> put_req_header("authorization", "Basic " <> Base.encode64("operator:" <> password))
    {:ok, view, html} = live(conn, "/")
    assert html =~ "marenostrum5"
    assert html =~ "ci-corpus"
    refute html =~ token
    render_click(view, "hpc_software")
    assert render_async(view, 5000) =~ "python/3.11.5-gcc"
    view |> element("button[phx-value-module='python/3.11.5-gcc']") |> render_click()
    assert render_async(view, 5000) =~ "Prerrequisitos: hdf5, mkl"
    render_submit(view, "hpc_module_preview", %{"modules" => ["python/3.11.5-gcc", "mkl/2025.2", "hdf5/1.14.1-2"]})
    assert render_async(view, 5000) =~ "Estado: preview"
    assert has_element?(view, "#hpc-module-preview li", "python/3.11.5-gcc")
    render_click(view, "hpc_transfer_diagnostics")
    assert render_async(view, 5000) =~ "dedicated_alias_not_configured"
    render_click(view, "hpc_runtime_inventory")
    assert render_async(view, 5000) =~ "matches_candidate"
    assert has_element?(view, "#hpc-runtime-inventory td", "jax-cuda12-plugin")
    assert render_click(view, "runtime_wheelhouses") =~ "No hay wheelhouses autorizados."
    assert render_click(view, "source_revisions") =~ "No hay revisiones Git autorizadas."
    assert render_click(view, "runtime_transfers") =~ "Destino de runtime no configurado"
    assert render_click(view, "budget") =~ "Disponible para reservar: 8.00 GPU-h"
    assert view |> form("form[phx-submit=budget_estimate]", allocation: %{nodes: "1", minutes: "30"}) |> render_submit() =~ "Estimación: 2.00 GPU-h"

    html = view |> form("form[phx-submit=create]", experiment: %{
      dataset_id: "ci-corpus", preset: "small", precision: "bf16",
      seq_len: "128", batch_per_device: "1", accumulation: "4",
      max_steps: "100", save_every: "20", nodes: "1", minutes: "30",
      seed: "42", learning_rate: "0.0001"
    }) |> render_submit()
    assert html =~ "Borrador creado"
    assert html =~ "DRAFT"
    assert view |> element("button[phx-value-action=submit]") |> render_click() =~ "Confirmar"
    assert view |> element("button[phx-click=confirm]") |> render_click() =~ "SUBMITTED"
    assert render_click(view, "status") =~ "RUNNING"
    render_click(view, "monitor")
    assert render_async(view, 5000) =~ "2.5"

    {:ok, experiments} = TrainingStudio.ApiClient.request(:get, "/experiments")
    assert [%{"id" => id, "job_id" => job}] = experiments
    assert is_binary(job)
    assert {:error, "API HTTP 409; refresh before retrying"} =
      TrainingStudio.ApiClient.request(:post, "/experiments/#{id}/submit")
    assert view |> element("button[phx-value-action=cancel]") |> render_click() =~ "Confirmar"
    render_click(view, "confirm")
    assert render_click(view, "status") =~ "CANCELLED"
    render_click(view, "inspect", %{"kind" => "checkpoints"})
    assert render_async(view, 5000) =~ "Recuperar paso 20"
    assert view |> element("button[phx-click=ask_recover]") |> render_click() =~ "Checkpoint paso 20"
    assert view |> element("button[phx-click=confirm]") |> render_click() =~ "Recuperación enviada"
    assert render_click(view, "status") =~ "RUNNING"
    assert render(view) =~ "Intento 2"
    assert render(view) =~ "1001"
    render_click(view, "science_evidence")
    assert render_async(view, 5000) =~ "Registro científico HPC"
    render_click(view, "science_ingest", %{"number" => "2"})
    assert render_async(view, 5000) =~ "Sin evidencia"
    render_click(view, "science_preview")
    assert render_async(view, 5000) =~ "SHA-256:"
    assert render_click(view, "science_queue") =~ "Estado de publicación: PENDING"
    assert render_click(view, "science_queue") =~ "Estado de publicación: PENDING"
    refute render(view) =~ token
  end
end
