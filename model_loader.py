"""
Compatibility module for loading models trained with different scikit-learn versions
"""
import pickle
import warnings
import numpy as np
import io

# Suppress warnings
warnings.filterwarnings('ignore')

class CompatibleUnpickler(pickle.Unpickler):
    """Custom unpickler that handles scikit-learn version compatibility"""
    
    def persistent_load(self, pid):
        """Handle persistent IDs"""
        return super().persistent_load(pid)
    
    def load_build(self):
        """Intercept build operations to patch node arrays"""
        super().load_build()
        
        # Check if we just loaded a Tree object and patch it
        if hasattr(self, 'stack') and len(self.stack) > 0:
            obj = self.stack[-1]
            if hasattr(obj, '__class__') and 'Tree' in str(type(obj)):
                try:
                    _patch_tree_nodes(obj)
                except:
                    pass  # If patching fails, continue anyway

def _patch_tree_nodes(tree_obj):
    """Patch tree nodes to add missing field"""
    if hasattr(tree_obj, 'nodes') and tree_obj.nodes is not None:
        nodes = tree_obj.nodes
        if isinstance(nodes, np.ndarray) and len(nodes.dtype.names) == 7:
            # Old format - need to add missing_go_to_left field
            new_dtype = np.dtype([
                ('left_child', '<i8'),
                ('right_child', '<i8'),
                ('feature', '<i8'),
                ('threshold', '<f8'),
                ('impurity', '<f8'),
                ('n_node_samples', '<i8'),
                ('weighted_n_node_samples', '<f8'),
                ('missing_go_to_left', 'u1')
            ])
            
            new_nodes = np.zeros(len(nodes), dtype=new_dtype)
            for field in nodes.dtype.names:
                new_nodes[field] = nodes[field]
            new_nodes['missing_go_to_left'] = 0
            
            # Try to set the nodes attribute
            try:
                tree_obj.nodes = new_nodes
            except:
                pass

def load_calorie_model(model_path='calorie_prediction_ensemble_pipeline.pkl'):
    """
    Load calorie prediction model with version compatibility handling
    """
    # Try joblib first (better for scikit-learn models)
    try:
        import joblib
        model = joblib.load(model_path)
        return model
    except ImportError:
        # joblib not available, try pickle
        pass
    except Exception as e:
        # joblib failed, try pickle as fallback
        error_msg = str(e)
        if 'incompatible dtype' in error_msg or 'node array' in error_msg:
            pass  # Will try pickle below
        else:
            # Some other error, try pickle anyway
            pass
    
    # Try pickle loading
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return model
    except (ValueError, TypeError, AttributeError) as e:
        error_msg = str(e)
        if 'incompatible dtype' in error_msg or 'node array' in error_msg:
            # Try joblib again with different approach
            try:
                import joblib
                return joblib.load(model_path)
            except:
                raise RuntimeError(
                    f"Model cannot be loaded due to scikit-learn version mismatch. "
                    f"Please install scikit-learn 1.2.2: pip install scikit-learn==1.2.2"
                ) from e
        else:
            raise
    except Exception as e:
        # Any other error
        raise

def _load_with_manual_patch(model_path):
    """
    Manual patch approach - modify pickle data before loading
    This is a workaround for scikit-learn version incompatibility
    """
    # Read the pickle file
    with open(model_path, 'rb') as f:
        data = f.read()
    
    # Try to use a monkey-patch approach at import time
    # We'll modify the sklearn tree module before loading
    import sklearn.tree._tree as tree_module
    
    # Store original
    original_check = getattr(tree_module, '_check_node_ndarray', None)
    
    def patched_check(expected_dtype, node_array):
        """Patched version that handles missing fields"""
        try:
            if original_check:
                return original_check(expected_dtype, node_array)
        except ValueError as e:
            if 'incompatible dtype' in str(e):
                # Check if we can fix it
                if hasattr(node_array, 'dtype') and len(node_array.dtype.names) == 7:
                    # Add missing field
                    new_dtype = np.dtype([
                        ('left_child', '<i8'),
                        ('right_child', '<i8'),
                        ('feature', '<i8'),
                        ('threshold', '<f8'),
                        ('impurity', '<f8'),
                        ('n_node_samples', '<i8'),
                        ('weighted_n_node_samples', '<f8'),
                        ('missing_go_to_left', 'u1')
                    ])
                    new_array = np.zeros(len(node_array), dtype=new_dtype)
                    for field in node_array.dtype.names:
                        new_array[field] = node_array[field]
                    new_array['missing_go_to_left'] = 0
                    return new_array
            raise
    
    # This won't work because _check_node_ndarray is a C function
    # Let's try a different approach - use joblib with compatibility mode
    try:
        import joblib
        # joblib sometimes handles version mismatches better
        return joblib.load(model_path)
    except Exception as joblib_error:
        # Last resort: provide helpful error message
        raise RuntimeError(
            f"Model cannot be loaded due to scikit-learn version mismatch. "
            f"Model was trained with scikit-learn 1.2.2, but you have {__import__('sklearn').__version__}. "
            f"Please install scikit-learn 1.2.2: pip install scikit-learn==1.2.2 "
            f"(requires Visual C++ Build Tools for Python 3.13)"
        ) from joblib_error

def load_diet_model(model_path='diet_recommendation_pipeline.pkl'):
    """
    Load diet recommendation model with version compatibility handling
    """
    # Try joblib first (better for scikit-learn models)
    try:
        import joblib
        model = joblib.load(model_path)
        return model
    except ImportError:
        # joblib not available, try pickle
        pass
    except Exception as e:
        # joblib failed, try pickle as fallback
        error_msg = str(e)
        if 'incompatible dtype' in error_msg or 'node array' in error_msg:
            pass  # Will try pickle below
        else:
            # Some other error, try pickle anyway
            pass
    
    # Try pickle loading
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return model
    except (ValueError, TypeError, AttributeError) as e:
        error_msg = str(e)
        if 'incompatible dtype' in error_msg or 'node array' in error_msg:
            # Try joblib again
            try:
                import joblib
                return joblib.load(model_path)
            except:
                raise RuntimeError(
                    f"Model cannot be loaded due to scikit-learn version mismatch. "
                    f"Please install scikit-learn 1.2.2: pip install scikit-learn==1.2.2"
                ) from e
        else:
            raise
    except Exception as e:
        # Any other error
        raise

