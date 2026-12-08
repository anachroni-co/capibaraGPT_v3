import Config
config :training_studio, TrainingStudioWeb.Endpoint,
  url: [host: "localhost"],
  http: [ip: {127, 0, 0, 1}, port: 4001],
  server: false,
  pubsub_server: TrainingStudio.PubSub,
  live_view: [signing_salt: "training-studio-v1"]
config :phoenix, :json_library, Jason
