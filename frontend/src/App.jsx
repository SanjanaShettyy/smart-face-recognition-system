import { useEffect,useState } from "react"
import Papa from "papaparse"
import "./App.css"

function App(){

const[rows,setRows]=useState([])

useEffect(()=>{

fetch("/attendance.csv")

.then(r=>r.text())

.then(data=>{

Papa.parse(
data,
{
header:true,

complete:(res)=>{

setRows(
res.data.filter(
r=>r.Name
)

)

}

}

)

})

},[])

return(

<div className="container">

<h1 className="title">

Smart Face Recognition

</h1>

<div className="cards">

<div className="card">

<h3>
Attendance Today
</h3>

<h1 className="big-number">

{
rows.length
}

</h1>

</div>

<div className="card">

<h3>
Recognition
</h3>

<h1 className="big-number">

{
rows.length>0
?"100%"
:"0%"
}

</h1>

</div>

</div>

<div className="table-box">

<h2>

Attendance Records

</h2>

<br/>

<table>

<thead>

<tr>

<th>Name</th>

<th>Time</th>

</tr>

</thead>

<tbody>

{

rows.map(
(
r,
i
)=>

<tr key={i}>

<td>

{
r.Name
}

</td>

<td>

{
r.Time
}

</td>

</tr>

)

}

</tbody>

</table>

</div>

</div>

)

}

export default App