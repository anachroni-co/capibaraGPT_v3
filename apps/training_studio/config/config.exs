import Config
config :training_studio, TrainingStudioWeb.Endpoint,
  url: [host: "127.0.0.1", port: 4001, scheme: "http"],
  check_origin: ["http://127.0.0.1:4001", "http://localhost:4001"],
  http: [ip: {127, 0, 0, 1}, port: 4001],
  server: false,
  pubsub_server: TrainingStudio.PubSub,
  live_view: [signing_salt: "training-studio-v1"]
config :phoenix, :json_library, Jason

if config_env() == :test do
  config :training_studio, TrainingStudioWeb.Endpoint,
    secret_key_base: String.duplicate("test-only-secret-", 8)
end
