import huggingface_hub as hf
import yaml

# Configure the Hugging Face HTTP client to skip SSL certificate verification
def hf_disable_ssl_verification():
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    if hasattr(hf, 'configure_http_backend'):
        # huggingface_hub < 1.0 uses requests
        import requests
        def backend_factory_requests() -> requests.Session:
            session = requests.Session()
            session.verify = False
            return session
        hf.configure_http_backend(backend_factory=backend_factory_requests)
    elif hasattr(hf, 'set_client_factory'):
        # huggingface_hub >= 1.0 uses httpx (1.x) or httpx2 (2.x). Use whichever
        # module the library's own client comes from, and replicate its defaults
        # (most importantly follow_redirects=True, since the Hub answers file
        # downloads with 307 redirects).
        import importlib
        from huggingface_hub.utils import _http
        httpx_mod = importlib.import_module(type(hf.get_session()).__module__.split('.')[0])

        hooks = {}
        if hasattr(_http, 'hf_request_event_hook'):
            hooks['request'] = [_http.hf_request_event_hook]
        def client_factory():
            return httpx_mod.Client(verify=False, follow_redirects=True, timeout=None, event_hooks=hooks)
        hf.set_client_factory(client_factory)

        if hasattr(hf, 'set_async_client_factory'):
            async_hooks = {}
            if hasattr(_http, 'async_hf_request_event_hook'):
                async_hooks['request'] = [_http.async_hf_request_event_hook]
            if hasattr(_http, 'async_hf_response_event_hook'):
                async_hooks['response'] = [_http.async_hf_response_event_hook]
            def async_client_factory():
                return httpx_mod.AsyncClient(verify=False, follow_redirects=True, timeout=None, event_hooks=async_hooks)
            hf.set_async_client_factory(async_client_factory)


# Also configure PyTorch to ignore SSL verification warnings when downloading models
def torch_hub_disable_ssl_verification():
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context
        

def hf_read_yaml(repo_id:str, filename:str):
    """Read a YAML file from the Hugging Face Hub."""
    f_local = hf.hf_hub_download(repo_id=repo_id, filename=filename)
    with open(f_local, 'r') as f:
        return yaml.safe_load(f)