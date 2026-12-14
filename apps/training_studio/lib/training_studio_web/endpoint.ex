defmodule TrainingStudioWeb.Endpoint do
  use Phoenix.Endpoint, otp_app: :training_studio
  @session [store: :cookie, key: "_training_studio", signing_salt: "studio-session",
            same_site: "Strict", http_only: true]
  socket "/live", Phoenix.LiveView.Socket,
    websocket: [connect_info: [session: @session]], longpoll: false
  plug Plug.Static, at: "/vendor/phoenix", from: {:phoenix, "priv/static"}, only: ["phoenix.js"]
  plug Plug.Static, at: "/vendor/live_view", from: {:phoenix_live_view, "priv/static"}, only: ["phoenix_live_view.js"]
  plug Plug.Static, at: "/assets", from: {:training_studio, "priv/static"}
  plug Plug.RequestId
  plug Plug.Session, @session
  plug TrainingStudioWeb.OperatorAuth
  plug :desktop_ready
  plug TrainingStudioWeb.Router

  defp desktop_ready(%Plug.Conn{method: "GET", request_path: "/desktop/ready"} = conn, _opts) do
    import Plug.Conn
    nonce = System.get_env("CAPIBARA_DESKTOP_NONCE", "")
    if byte_size(nonce) == 64 do
      conn |> put_resp_content_type("text/plain") |> send_resp(200, "capibara-phoenix:" <> nonce) |> halt()
    else
      conn |> send_resp(404, "Not found") |> halt()
    end
  end
  defp desktop_ready(conn, _opts), do: conn
end
