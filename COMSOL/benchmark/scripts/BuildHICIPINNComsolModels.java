import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.IOException;
import java.util.Locale;

public class BuildHICIPINNComsolModels {
  private static final String WORK = "C:/Users/Administrator/Documents/多基线对比PINN/comsol_build_corrected";
  private static final String INPUT = "C:/Users/Administrator/Documents/多基线对比PINN/comsol_inputs";

  private static void createBoxSelection(Model model, String tag, double xmin, double xmax, double ymin, double ymax) {
    model.component("comp1").selection().create(tag, "Box");
    model.component("comp1").selection(tag).set("entitydim", 1);
    model.component("comp1").selection(tag).set("xmin", xmin);
    model.component("comp1").selection(tag).set("xmax", xmax);
    model.component("comp1").selection(tag).set("ymin", ymin);
    model.component("comp1").selection(tag).set("ymax", ymax);
    model.component("comp1").selection(tag).set("condition", "inside");
  }

  private static void createInterpolation(Model model, String tag, String funcName, String filename,
                                          String[] argUnits, String funUnit) {
    model.component("comp1").func().create(tag, "Interpolation");
    model.component("comp1").func(tag).set("source", "file");
    model.component("comp1").func(tag).set("filename", filename);
    model.component("comp1").func(tag).set("struct", "spreadsheet");
    model.component("comp1").func(tag).importData();
    model.component("comp1").func(tag).set("funcname", funcName);
    model.component("comp1").func(tag).set("interp", "linear");
    model.component("comp1").func(tag).set("extrap", "const");
    model.component("comp1").func(tag).set("argunit", argUnits);
    model.component("comp1").func(tag).set("fununit", funUnit);
  }

  private static Model build(String direction) throws IOException {
    boolean rise = direction.equals("rise");
    String tag = rise ? "HICCOMSOLRise" : "HICCOMSOLFall";
    Model model = ModelUtil.create(tag);
    model.modelPath(WORK);
    model.label(rise ? "HIC-iPINN对比_COMSOL_上升" : "HIC-iPINN对比_COMSOL_下降");

    model.param().set("rho_w", "1000[kg/m^3]", "水密度");
    model.param().set("mu_w", "1e-3[Pa*s]", "动力黏度");
    model.param().set("Ksat", "0.58[m/day]", "GeoStudio饱和渗透系数");
    model.param().set("theta_s", "0.45", "饱和体积含水率");
    model.param().set("theta_r", "0.08", "残余体积含水率");
    model.param().set("A_vg", "10[kPa]", "GeoStudio van Genuchten A");
    model.param().set("n_vg", "2", "GeoStudio van Genuchten n");
    model.param().set("m_vg", "1-1/n_vg", "van Genuchten m");
    model.param().set("rate", "0.8[m/day]", "库水位变化速率");
    model.param().set("duration", "37", "整数求解天数");
    model.param().set("direction_sign", rise ? "1" : "-1", "上升为1，下降为-1");
    model.param().set("left_H0", rise ? "145[m]" : "175[m]", "左侧初始总水头");
    model.param().set("right_H", rise ? "157[m]" : "195[m]", "右侧恒定总水头");
    model.param().set("Rb_wet", "1e-3[1/s]", "浸水段外部库水连接导水系数");

    model.component().create("comp1", true);
    model.component("comp1").geom().create("geom1", 2);
    model.component("comp1").geom("geom1").lengthUnit("m");
    model.component("comp1").geom("geom1").create("pol1", "Polygon");
    model.component("comp1").geom("geom1").feature("pol1").label("GeoStudio有效渗流域");
    model.component("comp1").geom("geom1").feature("pol1").set("source", "table");
    model.component("comp1").geom("geom1").feature("pol1").set("table", new double[][]{{0,120},{400,136.06566},{400,220},{0,220}});
    model.component("comp1").geom("geom1").run();

    createBoxSelection(model, "selBottom", -1, 401, 119, 137);
    createBoxSelection(model, "selTop", -1, 401, 219, 221);
    createBoxSelection(model, "selLeft", -1, 1, 119, 221);
    createBoxSelection(model, "selRight", 399, 401, 135, 221);
    model.component("comp1").selection().create("selNoFlow", "Union");
    model.component("comp1").selection("selNoFlow").set("entitydim", 1);
    model.component("comp1").selection("selNoFlow").set("input", new String[]{"selBottom", "selTop"});

    model.component("comp1").mesh().create("mesh1");
    model.component("comp1").mesh("mesh1").label("GeoStudio 160×40映射网格（6601节点）");
    model.component("comp1").mesh("mesh1").create("map1", "Map");
    model.component("comp1").mesh("mesh1").feature("map1").selection().geom("geom1", 2);
    model.component("comp1").mesh("mesh1").feature("map1").selection().all();
    String[] distTags={"disBottom","disTop","disLeft","disRight"};
    String[] selTags={"selBottom","selTop","selLeft","selRight"};
    int[] counts={160,160,40,40};
    for(int i=0;i<distTags.length;i++){
      model.component("comp1").mesh("mesh1").feature("map1").create(distTags[i], "Distribution");
      model.component("comp1").mesh("mesh1").feature("map1").feature(distTags[i]).selection().named(selTags[i]);
      model.component("comp1").mesh("mesh1").feature("map1").feature(distTags[i]).set("numelem", counts[i]);
    }
    model.component("comp1").mesh("mesh1").run();
    int nquad=model.component("comp1").mesh("mesh1").getNumElem("quad");
    if(nquad!=6400) throw new RuntimeException("Expected 6400 quads, got "+nquad);
    System.out.println(direction.toUpperCase(Locale.ROOT)+"_QUADS="+nquad);
    System.out.println(direction.toUpperCase(Locale.ROOT)+"_VERTICES_BY_EULER="+((4*nquad+400)/2-nquad+1));

    createInterpolation(model, "initInt", "initHp", INPUT+"/day0_"+direction+"_6601_exact.txt", new String[]{"m","m"}, "m");
    createInterpolation(model, "klogInt", "klog", INPUT+"/geostudio_K_curve_log.txt", new String[]{"1"}, "1");

    model.component("comp1").variable().create("var1");
    model.component("comp1").variable("var1").label("GeoStudio本构变量");
    model.component("comp1").variable("var1").set("suction_kPa", "max(-p/(1[kPa]),0)");
    model.component("comp1").variable("var1").set("Se_gs", "if(p<0[Pa],(1+(suction_kPa/(A_vg/(1[kPa])))^n_vg)^(-m_vg),1)");
    model.component("comp1").variable("var1").set("theta_gs", "theta_r+(theta_s-theta_r)*Se_gs");
    model.component("comp1").variable("var1").set("Cm_gs", "if(p<0[Pa],(theta_s-theta_r)*m_vg*n_vg/(A_vg/(rho_w*9.80665[m/s^2]))*(suction_kPa/(A_vg/(1[kPa])))^(n_vg-1)*(1+(suction_kPa/(A_vg/(1[kPa])))^n_vg)^(-m_vg-1),0[1/m])");
    model.component("comp1").variable("var1").set("Krel_gs", "min(1,max(exp(klog(log(max(suction_kPa,0.01))))/(0.58),1e-14))");
    model.component("comp1").variable("var1").set("water_H", "left_H0+direction_sign*rate*t");
    model.component("comp1").variable("var1").set("review_level", "120[m]+2.5[m]*floor((water_H-120[m])/(2.5[m]))");

    model.component("comp1").physics().create("dl", "PorousMediaFlowRichards", "geom1");
    model.component("comp1").physics("dl").label("Richards方程（与GeoStudio参数一致）");
    model.component("comp1").physics("dl").prop("GravityEffects").set("IncludeGravity", true);
    model.component("comp1").physics("dl").feature("gr1").set("GravityType", "Acceleration");
    model.component("comp1").physics("dl").feature("gr1").set("D", "y");
    model.component("comp1").physics("dl").feature("gr1").set("GravitySource", "FromInterface");
    model.component("comp1").physics("dl").prop("ShapeProperty").set("order_pressure", 1);
    model.component("comp1").physics("dl").feature("usporous1").label("GeoStudio Richards材料");
    model.component("comp1").physics("dl").feature("usporous1").set("storageModelType", "fromliquid");
    model.component("comp1").physics("dl").feature("usporous1").set("fluidType", "incompressible");
    model.component("comp1").physics("dl").feature("usporous1").feature("fluid1").set("fluidType", "incompressible");
    model.component("comp1").physics("dl").feature("usporous1").feature("fluid1").set("rho_mat", "userdef");
    model.component("comp1").physics("dl").feature("usporous1").feature("fluid1").set("rho", "rho_w");
    model.component("comp1").physics("dl").feature("usporous1").feature("fluid1").set("rhoref_mat", "userdef");
    model.component("comp1").physics("dl").feature("usporous1").feature("fluid1").set("rhoref", "rho_w");
    model.component("comp1").physics("dl").feature("usporous1").feature("fluid1").set("mu_mat", "userdef");
    model.component("comp1").physics("dl").feature("usporous1").feature("fluid1").set("mu", "mu_w");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("permeabilityModelType", "conductivity");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("Ks", "Ksat");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("retentionModel", "userdef");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("theta_l", "theta_gs");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("Se", "Se_gs");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("Cm", "Cm_gs");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("kappa_r", "Krel_gs");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("theta_r", "theta_r");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("epsilon_mat", "userdef");
    model.component("comp1").physics("dl").feature("usporous1").feature("pm1").set("epsilon", "theta_s");

    model.component("comp1").physics("dl").feature("init1").set("InitType", "Hp");
    model.component("comp1").physics("dl").feature("init1").set("Hp", "initInt(x,y)");
    if (rise) {
      model.component("comp1").variable("var1").set("review_H", "if(y<=review_level,water_H,if(y>=review_level+2.5[m],left_H0,water_H+(left_H0-water_H)*(y-review_level)/(2.5[m])))");
      model.component("comp1").physics("dl").create("phLeft", "PressureHead", 1);
      model.component("comp1").physics("dl").feature("phLeft").label("左侧上升库水位节点线性Review边界");
      model.component("comp1").physics("dl").feature("phLeft").selection().named("selLeft");
      model.component("comp1").physics("dl").feature("phLeft").set("Hp0", "review_H-y");
    } else {
      model.component("comp1").physics("dl").create("plLeft", "PerviousLayer", 1);
      model.component("comp1").physics("dl").feature("plLeft").label("左侧下降节点级动态库水位Review边界");
      model.component("comp1").physics("dl").feature("plLeft").selection().named("selLeft");
      model.component("comp1").physics("dl").feature("plLeft").set("PerviousLayerType", "HydraulicHead");
      model.component("comp1").physics("dl").feature("plLeft").set("Hb", "water_H");
      model.component("comp1").physics("dl").feature("plLeft").set("Rb", "if(y<=review_level,Rb_wet,0[1/s])");
    }
    model.component("comp1").physics("dl").create("phRight", "PressureHead", 1);
    model.component("comp1").physics("dl").feature("phRight").label("右侧恒定总水头边界");
    model.component("comp1").physics("dl").feature("phRight").selection().named("selRight");
    model.component("comp1").physics("dl").feature("phRight").set("Hp0", "right_H-y");

    model.study().create("std1");
    model.study("std1").label(rise ? "上升瞬态参数化研究" : "下降瞬态参数化研究");
    model.study("std1").create("param", "Parametric");
    model.study("std1").feature("param").set("pname", new String[]{"rate", "duration"});
    model.study("std1").feature("param").set("punit", new String[]{"m/d", ""});
    model.study("std1").feature("param").set("sweeptype", "sparse");
    model.study("std1").feature("param").set("keepsol", "all");
    model.study("std1").create("time", "Transient");
    model.study("std1").feature("time").set("tunit", "d");
    model.study("std1").feature("time").set("tlist", "range(0,1,duration)");
    model.study("std1").feature("time").set("rtol", "0.005");

    model.study("std1").createAutoSequences("sol");
    model.sol("sol1").feature("t1").set("tstepsbdf", "strict");
    model.sol("sol1").feature("t1").set("maxorder", 1);
    model.sol("sol1").feature("t1").set("maxstepconstraintbdf", "const");
    model.sol("sol1").feature("t1").set("maxstepbdf", "0.1");
    model.sol("sol1").feature("t1").feature("fc1").set("maxiter", 25);
    model.sol("sol1").feature("t1").feature("fc1").set("dtech", "auto");
    model.sol("sol1").feature("t1").feature("fc1").set("jtech", "onevery");

    model.study("std1").feature("param").set("plistarr", new String[]{"0.8", "37"});
    model.save(WORK+"/HIC_COMSOL_"+direction+"_single_0p8.mph");

    StringBuilder rates=new StringBuilder(), durations=new StringBuilder();
    for(int i=8;i<=47;i++){
      double r=i/10.0; int d=(int)Math.floor(30.0/r+1e-12);
      if(rates.length()>0){rates.append(' ');durations.append(' ');}
      rates.append(String.format(Locale.US,"%.1f",r)); durations.append(d);
    }
    model.study("std1").feature("param").set("plistarr", new String[]{rates.toString(), durations.toString()});
    model.save(WORK+"/HIC_COMSOL_"+direction+"_40cases.mph");
    System.out.println(direction.toUpperCase(Locale.ROOT)+"_MODELS_SAVED");
    return model;
  }

  public static com.comsol.model.Model run() throws IOException {
    Model rise=build("rise"); ModelUtil.remove(rise.tag());
    Model fall=build("fall");
    return fall;
  }
  public static void main(String[] args) throws IOException { run(); }
}
