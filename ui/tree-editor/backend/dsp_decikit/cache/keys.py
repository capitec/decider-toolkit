class CacheKeys:
    @staticmethod
    def auth_session(session_id: str) -> str:
        return f"auth.session:{session_id}"

    @staticmethod
    def oidc_login_session(session_id: str) -> str:
        return f"oidc.login.sessions:{session_id}"

    @staticmethod
    def csrf_token(token: str) -> str:
        return f"csrf:{token}"

    # DatasetStore cache keys
    @staticmethod
    def dataset_store_schema(dataset_store_name: str, table_name: str) -> str:
        return f"dataset_store.schema:{dataset_store_name}:{table_name}"

    @staticmethod
    def dataset_store_preview(dataset_store_name: str, table_name: str, limit: int) -> str:
        return f"dataset_store.preview:{dataset_store_name}:{table_name}:{limit}"

    @staticmethod
    def dataset_store_table_info(dataset_store_name: str, table_name: str) -> str:
        return f"dataset_store.info:{dataset_store_name}:{table_name}"
