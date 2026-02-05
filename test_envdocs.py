#!/usr/bin/env python3
"""Tests for envdocs - Environment Variable Documentation Generator."""

import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from envdocs import (
    scan_file,
    scan_directory,
    generate_env_example,
    generate_markdown,
    generate_json,
    is_sensitive_var,
    VarSource,
)


class TestSensitiveDetection:
    """Test sensitive variable name detection."""
    
    def test_secret(self):
        assert is_sensitive_var("SECRET_KEY") is True
        assert is_sensitive_var("MY_SECRET") is True
    
    def test_password(self):
        assert is_sensitive_var("DATABASE_PASSWORD") is True
        assert is_sensitive_var("PASSWD") is True
    
    def test_token(self):
        assert is_sensitive_var("AUTH_TOKEN") is True
        assert is_sensitive_var("API_TOKEN") is True
    
    def test_api_key(self):
        assert is_sensitive_var("OPENAI_API_KEY") is True
        assert is_sensitive_var("APIKEY") is True
    
    def test_non_sensitive(self):
        assert is_sensitive_var("DEBUG") is False
        assert is_sensitive_var("HOST") is False
        assert is_sensitive_var("PORT") is False


class TestOsEnvironSubscript:
    """Test os.environ['VAR'] detection."""
    
    def test_string_key(self):
        content = """
import os
value = os.environ['DATABASE_URL']
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].name == "DATABASE_URL"
        assert vars[0].required is True
        assert vars[0].source == VarSource.OS_ENVIRON
    
    def test_double_quote_key(self):
        content = """
import os
value = os.environ["API_KEY"]
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].name == "API_KEY"
    
    def test_dynamic_key_flagged(self):
        content = """
import os
key_name = "DYNAMIC"
value = os.environ[key_name]
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, dynamic = scan_file(Path(f.name))
        assert len(vars) == 0
        assert len(dynamic) == 1


class TestOsGetenv:
    """Test os.getenv() detection."""
    
    def test_basic_getenv(self):
        content = """
import os
value = os.getenv('HOST')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].name == "HOST"
        assert vars[0].source == VarSource.OS_GETENV
    
    def test_getenv_with_default(self):
        content = """
import os
value = os.getenv('PORT', '8000')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].name == "PORT"
        assert vars[0].default == "'8000'"
        assert vars[0].required is False
    
    def test_getenv_with_none_default(self):
        content = """
import os
value = os.getenv('OPTIONAL', None)
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].required is False
    
    def test_getenv_with_int_default(self):
        content = """
import os
value = os.getenv('WORKERS', 4)
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].default == "4"


class TestOsEnvironGet:
    """Test os.environ.get() detection."""
    
    def test_environ_get(self):
        content = """
import os
value = os.environ.get('DEBUG', 'false')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].name == "DEBUG"
        assert vars[0].source == VarSource.OS_ENVIRON_GET
        assert vars[0].default == "'false'"


class TestPythonDecouple:
    """Test python-decouple config() detection."""
    
    def test_config_basic(self):
        content = """
from decouple import config
SECRET_KEY = config('SECRET_KEY')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].name == "SECRET_KEY"
        assert vars[0].source == VarSource.DECOUPLE
    
    def test_config_with_default(self):
        content = """
from decouple import config
DEBUG = config('DEBUG', default=False, cast=bool)
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].required is False
        assert vars[0].type_hint == "bool"


class TestEnvirons:
    """Test environs library detection."""
    
    def test_env_str(self):
        content = """
from environs import Env
env = Env()
HOST = env.str('HOST')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].name == "HOST"
        assert vars[0].type_hint == "str"
        assert vars[0].source == VarSource.ENVIRONS
    
    def test_env_int(self):
        content = """
from environs import Env
env = Env()
PORT = env.int('PORT', 8000)
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            vars, _ = scan_file(Path(f.name))
        assert len(vars) == 1
        assert vars[0].type_hint == "int"
        assert vars[0].required is False


class TestMultipleUsages:
    """Test handling of multiple usages of same variable."""
    
    def test_merge_usages(self):
        content = """
import os
# First usage without default
db_url = os.environ['DATABASE_URL']
# Second usage with description context
connection = os.getenv('DATABASE_URL', 'sqlite:///db.sqlite3')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            result = scan_directory(Path(f.name))
        assert len(result.env_vars) == 1
        var = result.env_vars['DATABASE_URL']
        assert var.usages == 2
        # Should have the default from second usage
        assert var.default is not None


class TestDirectoryScan:
    """Test directory scanning."""
    
    def test_scan_multiple_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create config.py
            (Path(tmpdir) / 'config.py').write_text("""
import os
DEBUG = os.getenv('DEBUG', 'false')
""")
            # Create app.py
            (Path(tmpdir) / 'app.py').write_text("""
import os
HOST = os.environ['HOST']
PORT = os.getenv('PORT', 8000)
""")
            result = scan_directory(Path(tmpdir))
        
        assert result.files_scanned == 2
        assert len(result.env_vars) == 3
        assert 'DEBUG' in result.env_vars
        assert 'HOST' in result.env_vars
        assert 'PORT' in result.env_vars


class TestEnvExampleOutput:
    """Test .env.example generation."""
    
    def test_basic_output(self):
        content = """
import os
SECRET = os.environ['SECRET_KEY']
DEBUG = os.getenv('DEBUG', 'false')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            result = scan_directory(Path(f.name))
        
        output = generate_env_example(result)
        assert 'SECRET_KEY' in output
        assert 'DEBUG' in output
        assert '<your-secret-here>' in output  # Sensitive should be masked
    
    def test_no_mask_option(self):
        content = """
import os
SECRET = os.getenv('SECRET_KEY', 'dev-secret')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            result = scan_directory(Path(f.name))
        
        output = generate_env_example(result, mask_sensitive=False)
        assert 'dev-secret' in output


class TestMarkdownOutput:
    """Test markdown documentation generation."""
    
    def test_basic_markdown(self):
        content = """
import os
SECRET = os.environ['SECRET_KEY']
DEBUG = os.getenv('DEBUG', 'false')
PORT = os.getenv('PORT', 8000)
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            result = scan_directory(Path(f.name))
        
        md = generate_markdown(result)
        assert '# Environment Variables' in md
        assert 'SECRET_KEY' in md
        assert 'DEBUG' in md
        assert 'Required' in md
        assert 'Optional' in md


class TestJsonOutput:
    """Test JSON output generation."""
    
    def test_json_structure(self):
        content = """
import os
HOST = os.environ['HOST']
PORT = os.getenv('PORT', 8000)
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            result = scan_directory(Path(f.name))
        
        import json
        output = generate_json(result)
        data = json.loads(output)
        
        assert 'variables' in data
        assert 'summary' in data
        assert len(data['variables']) == 2
        assert data['summary']['total'] == 2


class TestSensitiveHandling:
    """Test sensitive variable handling."""
    
    def test_sensitive_vars_detected(self):
        content = """
import os
API_KEY = os.environ['OPENAI_API_KEY']
DATABASE_URL = os.environ['DATABASE_URL']
DEBUG = os.getenv('DEBUG', 'false')
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            result = scan_directory(Path(f.name))
        
        assert result.env_vars['OPENAI_API_KEY'].sensitive is True
        assert result.env_vars['DATABASE_URL'].sensitive is True
        assert result.env_vars['DEBUG'].sensitive is False


class TestComplexPatterns:
    """Test complex usage patterns."""
    
    def test_multiple_patterns_same_file(self):
        content = """
import os
from decouple import config
from environs import Env

env = Env()

# os.environ
DB_HOST = os.environ['DB_HOST']

# os.getenv
DB_PORT = os.getenv('DB_PORT', 5432)

# os.environ.get
DB_NAME = os.environ.get('DB_NAME', 'mydb')

# decouple
SECRET_KEY = config('SECRET_KEY')

# environs
DEBUG = env.bool('DEBUG', False)
"""
        with tempfile.NamedTemporaryFile(suffix='.py', delete=False) as f:
            f.write(content.encode())
            f.flush()
            result = scan_directory(Path(f.name))
        
        assert len(result.env_vars) == 5
        assert result.env_vars['DB_HOST'].source == VarSource.OS_ENVIRON
        assert result.env_vars['DB_PORT'].source == VarSource.OS_GETENV
        assert result.env_vars['DB_NAME'].source == VarSource.OS_ENVIRON_GET
        assert result.env_vars['SECRET_KEY'].source == VarSource.DECOUPLE
        assert result.env_vars['DEBUG'].source == VarSource.ENVIRONS


def run_tests():
    """Run all tests and report results."""
    import traceback
    
    test_classes = [
        TestSensitiveDetection,
        TestOsEnvironSubscript,
        TestOsGetenv,
        TestOsEnvironGet,
        TestPythonDecouple,
        TestEnvirons,
        TestMultipleUsages,
        TestDirectoryScan,
        TestEnvExampleOutput,
        TestMarkdownOutput,
        TestJsonOutput,
        TestSensitiveHandling,
        TestComplexPatterns,
    ]
    
    passed = 0
    failed = 0
    
    for test_class in test_classes:
        instance = test_class()
        for method_name in dir(instance):
            if method_name.startswith('test_'):
                method = getattr(instance, method_name)
                try:
                    method()
                    print(f"  ✓ {test_class.__name__}.{method_name}")
                    passed += 1
                except AssertionError as e:
                    print(f"  ✗ {test_class.__name__}.{method_name}")
                    print(f"    {e}")
                    failed += 1
                except Exception as e:
                    print(f"  ✗ {test_class.__name__}.{method_name}")
                    print(f"    Error: {e}")
                    traceback.print_exc()
                    failed += 1
    
    print(f"\n{'='*40}")
    print(f"Results: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
