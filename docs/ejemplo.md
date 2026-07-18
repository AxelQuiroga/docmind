# Guía de Hooks en React

## useState

useState es un hook que permite agregar estado a componentes funcionales.
Se llama así: const [state, setState] = useState(initialValue).

Ejemplo:
```javascript
const [contador, setContador] = useState(0);
El valor inicial solo se usa la primera vez que se renderiza el componente.
Para actualizar, llamás a setContador con el nuevo valor.
useEffect
useEffect permite ejecutar efectos secundarios en componentes funcionales.
Se ejecuta después del renderizado del componente.
Sintaxis:
useEffect(() => {
  // código del efecto
  return () => {
    // limpieza (opcional)
  };
}, [dependencias]);
Si el array de dependencias está vacío [], el efecto se ejecuta solo una vez.
Si tiene dependencias, se ejecuta cuando esas dependencias cambian.
useRef
useRef permite crear una referencia mutable que persiste entre renders.
Útil para acceder a elementos del DOM directamente.
Ejemplo:
const inputRef = useRef(null);
inputRef.current.focus();
No causa re-renderizado cuando su valor cambia.
useMemo
useMemo memoiza un valor computado para evitar recálculos innecesarios.
Solo se recalcula cuando sus dependencias cambian.
Ejemplo:
const valorMemoizado = useMemo(() => {
  return costlyCalculation(a, b);
}, [a, b]);
useCallback
useCallback memoiza una función para evitar que se recree en cada render.
Útil cuando se pasa una función como prop a componentes hijos.
Ejemplo:
const handleClick = useCallback(() => {
  console.log('Click', id);
}, [id]);
