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
  plug TrainingStudioWeb.Router
end
