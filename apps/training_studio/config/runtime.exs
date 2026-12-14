import Config
if System.get_env("PHX_SERVER") == "true" do
  secret = System.fetch_env!("SECRET_KEY_BASE")
  if byte_size(secret) < 64, do: raise("SECRET_KEY_BASE must be at least 64 bytes")
  for name <- ["TRAINING_API_TOKEN", "STUDIO_PASSWORD"] do
    if byte_size(System.fetch_env!(name)) < 32, do: raise("#{name} must be at least 32 bytes")
  end
  config :training_studio, TrainingStudioWeb.Endpoint,
    server: true, secret_key_base: secret
end
