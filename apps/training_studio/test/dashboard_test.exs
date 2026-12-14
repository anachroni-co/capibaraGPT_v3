defmodule TrainingStudioWeb.DashboardTest do
  use ExUnit.Case, async: false
  import Phoenix.ConnTest
  import Phoenix.LiveViewTest
  import Plug.Conn
  @endpoint TrainingStudioWeb.Endpoint

  setup do
    names = ["STUDIO_PASSWORD", "TRAINING_API_TOKEN"]
    previous = Enum.map(names, &{&1, System.get_env(&1)})
    password = String.duplicate("p", 40)
    token = String.duplicate("t", 40)
    System.put_env("STUDIO_PASSWORD", password)
    System.put_env("TRAINING_API_TOKEN", token)
    old = Application.get_env(:training_studio, :api_request_options)
    on_exit(fn ->
      Enum.each(previous, fn {name, value} ->
        if value, do: System.put_env(name, value), else: System.delete_env(name)
      end)
      if old, do: Application.put_env(:training_studio, :api_request_options, old),
        else: Application.delete_env(:training_studio, :api_request_options)
    end)
    Application.put_env(:training_studio, :api_request_options, plug: fn conn ->
      conn = Plug.Conn.fetch_query_params(conn)
      assert get_req_header(conn, "authorization") == ["Bearer " <> token]
      response = case {conn.method, conn.request_path} do
        {"GET", "/clusters"} -> [%{id: "marenostrum5", max_nodes: 2, max_minutes: 60}]
        {"GET", "/datasets"} -> [%{id: "corpus"}]
        {"GET", "/experiments"} -> []
        _ -> raise "Unexpected API request: #{conn.method} #{conn.request_path}"
      end
      conn |> put_resp_content_type("application/json") |> send_resp(200, Jason.encode!(response))
    end)
    {:ok, password: password, token: token}
  end

  test "rejects unauthenticated access" do
    assert build_conn() |> get("/") |> response(401)
  end

  test "authenticated operator sees catalogs without exposing bearer token", %{password: password, token: token} do
    conn = build_conn() |> put_req_header("authorization", "Basic " <> Base.encode64("operator:" <> password))
    {:ok, view, html} = live(conn, "/")
    assert html =~ "Capibara Training Studio"
    assert html =~ "marenostrum5"
    assert html =~ "corpus"
    refute html =~ token
    assert render_click(view, "refresh") =~ "marenostrum5"
  end
end
